#!/usr/bin/env python3
"""measurements/ingest.py — stdlib-only ingestion CLI for measurements.db.

Usage (run from anywhere; paths are resolved relative to the current directory
for positional arguments and relative to the repo root for internal defaults):

    python3 measurements/ingest.py init
    python3 measurements/ingest.py bench-result <result.json> --role rig-a|rig-b|dev
    python3 measurements/ingest.py prehoc
    python3 measurements/ingest.py seed

All subcommands accept `--db PATH` before or after the subcommand name
(default: measurements/measurements.db next to this script). Python 3 standard
library only (sqlite3, json, argparse, hashlib, pathlib, re, time) — no pip
deps, no YAML, no prose docs.

Design rules encoded here:
  * Schema lives in measurements/schema.sql; this script never creates tables
    itself. `init` executes schema.sql (CREATE TABLE IF NOT EXISTS, so it is
    safe to re-run against an existing DB).
  * Source variants are never silently reconciled: every baseline/claim row
    carries source_path + source_quote + label, and the deterministic
    baseline_key includes the value/source/label so conflicting numbers coexist.
  * Idempotency:
      - bench-result: run_key = role|result_path|timestamp_utc|status; an
        existing run with the same key is deleted (children cascade) and
        re-inserted, and prior bench_result_* baselines for the same
        source_path are replaced in the same transaction, so re-ingesting a
        file (even with changed numbers) produces no duplicate or stale rows.
      - prehoc: clears the prehoc-generated tables and re-inserts both JSON
        files, so a regenerated designs.json/sim_results.json (e.g. updated
        expert_bytes) replaces stale rows.
      - seed / init: upserts on natural keys (host_alias, name+quant, recipe
        name, baseline_key, fact_key, artifact path).
  * Race handling: prehoc files (and bench result.json) may be rewritten by
    another head while we read them; `_load_json_retry` waits 60 s and retries
    once on a JSON parse/decode error rather than recording a half file.
  * benchmarks are ingested from the real harness output schema produced by
    bench/microbench.py::run_benchmarks() (steps A/B/C/D, optional check_only).
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DB = SCRIPT_DIR / "measurements.db"
SCHEMA_PATH = SCRIPT_DIR / "schema.sql"

# Public harness roles: rig-a / rig-b are hardware-sample testbeds, dev is a
# non-rig machine used for harness verification. Role -> machine resolution is
# data-driven through the machines table (role_alias -> host_alias); no host
# name or CPU model is hardcoded here.
ROLES = ("rig-a", "rig-b", "dev")

HARNESS_NAME = "bench/microbench.py"
MODEL_BASE_NAME = "Qwen4-35B-A3B-GSQ-RCO"

# V1 standard quants + IQ labels that may appear in a model filename.
_QUANT_TOKENS = (
    "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS",
    "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
    "Q3_K_M", "Q3_K_S", "Q2_K", "Q3_K_XXS",
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def now_utc():
    """ISO-8601 UTC timestamp string."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def display_path(path, repo_root=REPO_ROOT):
    """Repo-relative POSIX path when inside the repo, else absolute string."""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except (ValueError, OSError):
        return str(p)


def _sanitize_path(path):
    """Replace any absolute home prefix with "~/" before storing a path.

    Stored paths must never leak an account name: `/home/<user>/...`,
    `/Users/<user>/...` and `/root/...` collapse to `~/...`.
    """
    if not isinstance(path, str) or not path:
        return path
    m = re.match(r"^/(?:home|Users)/[^/]+(?=/|$)", path)
    if m:
        rest = path[m.end():]
        return "~" + rest if rest else "~"
    if path == "/root":
        return "~"
    if path.startswith("/root/"):
        return "~" + path[len("/root"):]
    return path


def _display(path, repo_root=REPO_ROOT):
    """Repo-relative display path with any home prefix sanitized to "~/"."""
    return _sanitize_path(display_path(path, repo_root))


def sha256_file(path):
    """Streaming sha256 hex digest of a local file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def connect(db_path):
    """Open a connection with foreign keys ON and Row access."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _load_json_retry(path, retries=1, delay_s=60.0):
    """Load JSON, retrying once after delay_s on a parse/race error.

    Another head regenerates prehoc/designs.json and prehoc/sim_results.json
    (and can rewrite reports/microbench/result.json) while we read them. A
    JSONDecodeError/UnicodeDecodeError usually means we caught a partial write;
    sleep and retry once instead of failing or ingesting a truncated file.
    """
    path = Path(path)
    last_exc = None
    for attempt in range(retries + 1):
        try:
            return json.loads(path.read_text())
        except (ValueError, UnicodeDecodeError) as exc:
            last_exc = exc
            if attempt < retries:
                print(
                    f"WARNING: {path} not valid JSON yet ({exc}); waiting "
                    f"{delay_s:.0f}s and retrying",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay_s)
    raise ValueError(f"cannot parse JSON {path}: {last_exc}")


def _upsert(conn, table, data, conflict_cols):
    """INSERT ... ON CONFLICT DO UPDATE for a row dict; returns lastrowid."""
    cols = list(data.keys())
    placeholders = ",".join("?" for _ in cols)
    updates = [c for c in cols if c not in conflict_cols]
    sql = (
        f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT({','.join(conflict_cols)}) "
    )
    if updates:
        sql += "DO UPDATE SET " + ",".join(f"{c}=excluded.{c}" for c in updates)
    else:
        sql += "DO NOTHING"
    cur = conn.execute(sql, [data[c] for c in cols])
    return cur.lastrowid


def artifact_upsert(conn, path, kind, note=None, display=None):
    """Record/refresh an artifact row (path, kind, sha256, size_bytes).

    `display` overrides the stored path label when the bytes were read from a
    temporary copy (e.g. a branch blob written to /tmp) but represent a repo
    file such as prehoc/designs.json.
    """
    p = Path(path)
    if not p.exists():
        return None
    rel = _sanitize_path(display if display else display_path(p))
    data = {
        "path": rel,
        "kind": kind,
        "sha256": sha256_file(p),
        "size_bytes": p.stat().st_size,
        "note": note,
        "ingested_at": now_utc(),
    }
    _upsert(conn, "artifacts", data, ["path"])
    return rel


def _int_bool(value):
    if value is None:
        return None
    return 1 if bool(value) else 0


def _norm_upper(text):
    return (text or "").upper()


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

def init_db(db_path=DEFAULT_DB, schema_path=SCHEMA_PATH):
    """Create the SQLite DB from schema.sql (idempotent: IF NOT EXISTS)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = Path(schema_path).read_text()
    conn = connect(db_path)
    try:
        conn.executescript(schema_sql)
        with conn:
            artifact_upsert(conn, schema_path, "schema", "SQLite DDL installed by ingest.py init")
    finally:
        conn.close()
    return db_path


# ---------------------------------------------------------------------------
# bench-result (bench/microbench.py result.json)
# ---------------------------------------------------------------------------

def _infer_quant(path_text):
    """Best-effort quant label from a GGUF filename; None if unknown."""
    if not path_text:
        return None
    base = path_text.replace("\\", "/").split("/")[-1]
    for token in _QUANT_TOKENS:
        if token in base:
            return token
    m = re.search(r"(IQ\d(?:_[A-Z0-9]+)+|Q\d(?:_[A-Z0-9]+)*|F16)", base)
    return m.group(1) if m else None


def _basename(path_text):
    return (path_text or "").replace("\\", "/").split("/")[-1]


def _parse_flag_int(flags, names):
    """Extract an integer flag value from a whitespace-separated flags string."""
    if not flags:
        return None
    for name in names:
        m = re.search(r"(?:^|\s)" + re.escape(name) + r"[=\s]+(\d+)", flags)
        if m:
            return int(m.group(1))
    return None


def _infer_commit(binary_path):
    """Pull a llama.cpp commit-looking token out of a binary path, if present."""
    if not binary_path:
        return None
    m = re.search(r"llama[-_]([0-9a-f]{7,40})", binary_path)
    return m.group(1) if m else None


def _ensure_machine(conn, role, arch, result_path):
    """Resolve (or create) the machine row for a harness role.

    Role -> machine resolution goes through the machines table (role_alias ->
    host_alias). If the role has no machine row yet (fresh/test DB), one is
    created with host_alias = role and a neutral hardware description, then
    the harness arch section fills the observed CPU fields. Returns host_alias.
    """
    row = conn.execute(
        "SELECT host_alias FROM machines WHERE role_alias = ?", (role,)
    ).fetchone()
    if row:
        host = row["host_alias"]
    else:
        host = role
        now = now_utc()
        conn.execute(
            "INSERT INTO machines(host_alias, role_alias, display_name, source_path, "
            "notes, updated_at) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(host_alias) DO UPDATE SET "
            "role_alias=COALESCE(machines.role_alias, excluded.role_alias), "
            "updated_at=excluded.updated_at",
            (
                host,
                role,
                "DEV machine (not a rig)" if role == "dev" else host,
                _display(result_path),
                (
                    "DEV machine (not a rig): auto-created from bench/microbench.py "
                    "result ingestion; used for harness verification."
                    if role == "dev"
                    else "auto-created from bench/microbench.py result ingestion"
                ),
                now,
            ),
        )
        row = conn.execute(
            "SELECT host_alias FROM machines WHERE host_alias = ?", (host,)
        ).fetchone()
        host = row["host_alias"]

    arch = arch or {}
    model_name = arch.get("model_name")
    logical_cores = arch.get("logical_cores")
    avx = _int_bool(arch.get("avx"))
    avx2 = _int_bool(arch.get("avx2"))
    f16c = _int_bool(arch.get("f16c"))
    fma = _int_bool(arch.get("fma"))
    conn.execute(
        "UPDATE machines SET "
        "cpu_model=COALESCE(cpu_model, ?), "
        "logical_cores=COALESCE(logical_cores, ?), "
        "avx=COALESCE(avx, ?), avx2=COALESCE(avx2, ?), "
        "f16c=COALESCE(f16c, ?), fma=COALESCE(fma, ?), "
        "updated_at=? "
        "WHERE host_alias=?",
        (model_name, logical_cores, avx, avx2, f16c, fma, now_utc(), host),
    )
    return host


def _find_model_id(conn, model_path, quant, expert_count, top_k):
    """Find a seeded model matching quant/counts or shard basename."""
    if quant:
        row = conn.execute(
            "SELECT model_id FROM models WHERE quant = ? "
            "AND (expert_count IS NULL OR expert_count = ?) "
            "AND (top_k IS NULL OR top_k = ?) ORDER BY model_id LIMIT 1",
            (quant, expert_count, top_k),
        ).fetchone()
        if row:
            return row["model_id"]
    if model_path:
        base = _basename(model_path)
        rows = conn.execute(
            "SELECT m.model_id, s.path FROM models m "
            "JOIN model_shards s ON s.model_id = m.model_id"
        ).fetchall()
        for r in rows:
            if _basename(r["path"]) == base:
                return r["model_id"]
    return None


def _ensure_model(conn, model_info, result_path):
    """Resolve (or create) the model row for a bench result.

    Returns (model_id, model_name, quant). Seeded Q4_K_S/IQ3_XXS rows are
    reused via quant+expert_count+top_k or shard basename; an unknown model is
    created with the metadata the harness result actually contains (no invented
    expert_bytes).
    """
    model_info = model_info or {}
    path_text = model_info.get("path")
    ple_text = model_info.get("ple")
    expert_count = model_info.get("expert_count")
    top_k = model_info.get("top_k")
    blocks = model_info.get("blocks")
    quant = _infer_quant(path_text) or "unknown"
    disp_result = _display(result_path)

    model_id = _find_model_id(conn, path_text, quant, expert_count, top_k)
    if model_id is None:
        name = MODEL_BASE_NAME
        if path_text:
            base = _basename(path_text)
            m = re.split(r"-(?:IQ\d|Q\d|F16)", base)[0]
            if m:
                name = m
        row = conn.execute(
            "SELECT model_id, name, quant FROM models WHERE name = ? AND quant = ?",
            (name, quant),
        ).fetchone()
        if row:
            model_id = row["model_id"]
        else:
            now = now_utc()
            data = {
                "name": name,
                "quant": quant,
                "layers": blocks,
                "expert_count": expert_count,
                "top_k": top_k,
                "provenance": f"created from bench result {disp_result}",
                "source_path": disp_result,
                "notes": "auto-created by ingest.py bench-result; expert_bytes unknown from result.json",
            }
            _upsert(conn, "models", data, ["name", "quant"])
            row = conn.execute(
                "SELECT model_id FROM models WHERE name = ? AND quant = ?",
                (name, quant),
            ).fetchone()
            model_id = row["model_id"]
    row = conn.execute(
        "SELECT model_id, name, quant FROM models WHERE model_id = ?", (model_id,)
    ).fetchone()
    model_id, name, quant = row["model_id"], row["name"], row["quant"]

    # Keep observed shard paths as provenance variants (no byte counts invented).
    for shard_no, role, raw_shard_path in (
        (1, "main", path_text),
        (2, "ple", ple_text),
    ):
        if not raw_shard_path:
            continue
        shard_path = _sanitize_path(raw_shard_path)
        exists = conn.execute(
            "SELECT 1 FROM model_shards WHERE model_id = ? AND path = ?",
            (model_id, shard_path),
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO model_shards(model_id, shard_no, role, path, note, source_path) "
                "VALUES (?,?,?,?,?,?)",
                (
                    model_id,
                    shard_no,
                    role,
                    shard_path,
                    "observed in bench/microbench.py result.json (bytes not recorded in result)",
                    disp_result,
                ),
            )
    return model_id, name, quant


def _ensure_recipe(conn, role, machine, model_id, model_name, quant, result,
                   result_path, timestamp):
    """Create/upsert the recipe row describing this result.json's server config."""
    server = result.get("server") or {}
    bench = result.get("bench") or {}
    sweep = result.get("sweep") or {}
    flags = server.get("flags")
    binary = _sanitize_path(server.get("binary"))
    disp_result = _display(result_path)
    threads = sweep.get("concurrent_threads") if isinstance(sweep, dict) else None
    parallel = _parse_flag_int(flags, ["--parallel", "-np"])
    context = _parse_flag_int(flags, ["-c", "--ctx-size"])
    commit = _infer_commit(binary) if binary else None
    name = f"bench-{role}-{quant or 'unknown'}-{timestamp}"
    notes = (
        "auto-created from bench/microbench.py result.json; "
        f"bench.threads={bench.get('threads')!r}; "
        f"bench.concurrent={bench.get('concurrent')!r}; "
        "threads column is the step-D concurrent_threads when known"
    )
    if commit:
        notes += f"; commit inferred from server.binary path ({binary})"
    data = {
        "name": name,
        "machine": machine,
        "model": f"{model_name} [{quant}]",
        "model_id": model_id,
        "llama_cpp_commit": commit,
        "binary": binary,
        "flags": flags,
        "threads": threads,
        "parallel": parallel,
        "context": context,
        "source_path": disp_result,
        "source_quote": None,
        "notes": notes,
        "created_at": now_utc(),
    }
    _upsert(conn, "recipes", data, ["name"])
    row = conn.execute("SELECT recipe_id FROM recipes WHERE name = ?", (name,)).fetchone()
    return row["recipe_id"]


def _baseline_key(machine, model, quant, threads, n, metric, value,
                  source_path, label):
    payload = json.dumps(
        [machine, model, quant, threads, n, metric, float(value), source_path, label],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def add_baseline(conn, machine, model, quant, threads, n, metric, value, unit,
                 locked, label, source_path, source_quote, note=None,
                 recipe_id=None):
    """Upsert one baseline/claim row keyed by its deterministic baseline_key."""
    key = _baseline_key(machine, model, quant, threads, n, metric, value,
                        source_path, label)
    data = {
        "baseline_key": key,
        "machine": machine,
        "model": model,
        "quant": quant,
        "threads": threads,
        "n": n,
        "metric": metric,
        "value": float(value),
        "unit": unit,
        "locked": 1 if locked else 0,
        "label": label,
        "source_path": source_path,
        "source_quote": source_quote,
        "recipe_id": recipe_id,
        "note": note,
    }
    _upsert(conn, "baselines", data, ["baseline_key"])
    return key


def ingest_bench_result(db_path, result_path, role):
    """Ingest one bench/microbench.py result.json.

    Handles the real run_benchmarks() schema for full runs (steps A/B/C/D) and
    check_only runs (steps A/B only; sweep/concurrent absent). Idempotent on
    (role, result_path, timestamp_utc, status). Also records measured baseline
    rows (DRAM BW, thread-sweep tg, aggregate concurrent pp/tg) with provenance.
    """
    result_path = Path(result_path)
    result = _load_json_retry(result_path)
    if not isinstance(result, dict):
        raise ValueError(f"bench result {result_path} is not a JSON object")

    arch = result.get("arch") or {}
    bw = result.get("bw") or {}
    model_info = result.get("model") or {}
    server = result.get("server") or {}
    bench = result.get("bench") or {}
    sweep = result.get("sweep") or {}
    concurrent = result.get("concurrent") or {}

    timestamp = result.get("timestamp_utc") or now_utc()
    disp_result = _display(result_path)
    check_only = bool(result.get("check_only", False))
    status = "check_only" if check_only else "complete"
    run_key = f"{role}|{disp_result}|{timestamp}|{status}"

    conn = connect(db_path)
    try:
        with conn:
            machine = _ensure_machine(conn, role, arch, result_path)
            model_id, model_name, quant = _ensure_model(conn, model_info, result_path)
            recipe_id = _ensure_recipe(
                conn, role, machine, model_id, model_name, quant,
                result, result_path, timestamp,
            )

            verdict = sweep.get("memory_bound") if isinstance(sweep, dict) else None
            sweep_rows = sweep.get("rows") or [] if isinstance(sweep, dict) else []
            concurrent_threads = (
                sweep.get("concurrent_threads") if isinstance(sweep, dict) else None
            )
            notes = []
            if not result.get("timestamp_utc"):
                notes.append("timestamp_utc missing; ingestion time used")
            notes_text = "; ".join(notes) if notes else None

            # Re-ingest replaces the prior run and cascades to child tables.
            conn.execute("DELETE FROM runs WHERE run_key = ?", (run_key,))
            # Replace this file's measured baselines too, so changed numbers in
            # a re-read result.json do not accumulate stale bench_result_* rows.
            conn.execute(
                "DELETE FROM baselines WHERE source_path = ? "
                "AND label LIKE 'bench_result_%'",
                (disp_result,),
            )

            run_data = {
                "run_key": run_key,
                "harness": result.get("harness") or HARNESS_NAME,
                "template_path": _sanitize_path(result.get("template")),
                "result_path": disp_result,
                "timestamp_utc": timestamp,
                "machine": machine,
                "recipe_id": recipe_id,
                "model_id": model_id,
                "status": status,
                "role": role,
                "check_only": _int_bool(check_only),
                "bench_threads_json": json.dumps(bench.get("threads")),
                "concurrent_levels_json": json.dumps(bench.get("concurrent")),
                "n_predict": bench.get("n_predict"),
                "repeats": bench.get("repeats"),
                "load_guard": _int_bool(bench.get("load_guard")),
                "out_dir": _sanitize_path(bench.get("out_dir")),
                "prompt_chars": bench.get("prompt_chars"),
                "model_path": _sanitize_path(model_info.get("path")),
                "ple_path": _sanitize_path(model_info.get("ple")),
                "server_binary": _sanitize_path(server.get("binary")),
                "server_flags": server.get("flags"),
                "server_host": server.get("host"),
                "server_port": server.get("port"),
                "expert_count": model_info.get("expert_count"),
                "top_k": model_info.get("top_k"),
                "blocks": model_info.get("blocks"),
                "sweep_concurrent_threads": concurrent_threads,
                "sweep_memory_bound_threads": (
                    verdict.get("threads") if isinstance(verdict, dict) else None
                ),
                "sweep_next_threads": (
                    verdict.get("next_threads") if isinstance(verdict, dict) else None
                ),
                "sweep_tg_delta_fraction": (
                    verdict.get("tg_delta_fraction") if isinstance(verdict, dict) else None
                ),
                "sweep_threshold": (
                    verdict.get("threshold") if isinstance(verdict, dict) else None
                ),
                "notes": notes_text,
                "ingested_at": now_utc(),
            }
            cur = conn.execute(
                "INSERT INTO runs (%s) VALUES (%s)"
                % (",".join(run_data), ",".join("?" for _ in run_data)),
                [run_data[k] for k in run_data],
            )
            run_id = cur.lastrowid

            # step A: arch
            if arch:
                conn.execute(
                    "INSERT INTO arch_measurements(run_id, machine, model_name, "
                    "logical_cores, avx, avx2, f16c, fma, flags_observed_json, "
                    "captured_at, source_path) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        machine,
                        arch.get("model_name"),
                        arch.get("logical_cores"),
                        _int_bool(arch.get("avx")),
                        _int_bool(arch.get("avx2")),
                        _int_bool(arch.get("f16c")),
                        _int_bool(arch.get("fma")),
                        json.dumps(arch.get("flags_observed") or []),
                        timestamp,
                        disp_result,
                    ),
                )

            # step B: bandwidth summary + per-thread samples
            bw_id = None
            if bw:
                checksum = bw.get("checksum")
                cur = conn.execute(
                    "INSERT INTO bw_summary(run_id, machine, gbps, bytes_per_second, "
                    "peak_threads, method, buffer_bytes, reps, checksum, captured_at, "
                    "source_path) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        machine,
                        bw.get("gbps"),
                        bw.get("bytes_per_second"),
                        bw.get("peak_threads"),
                        bw.get("method"),
                        bw.get("buffer_bytes"),
                        bw.get("reps"),
                        None if checksum is None else str(checksum),
                        timestamp,
                        disp_result,
                    ),
                )
                bw_id = cur.lastrowid
                for sample in bw.get("threads") or []:
                    if sample.get("threads") is None:
                        continue
                    conn.execute(
                        "INSERT OR REPLACE INTO bw_samples(bw_id, run_id, machine, "
                        "threads, gbps, bytes_per_second) VALUES (?,?,?,?,?,?)",
                        (
                            bw_id,
                            run_id,
                            machine,
                            sample.get("threads"),
                            sample.get("gbps"),
                            sample.get("bytes_per_second"),
                        ),
                    )
                add_baseline(
                    conn, machine, model_name, quant, None, None,
                    "dram_read_bw_gbps", bw.get("gbps"), "GB/s", 0,
                    "bench_result_bw", disp_result, None,
                    note=(
                        f"role={role}; peak at T={bw.get('peak_threads')}; "
                        f"method={bw.get('method')}"
                    ),
                )

            # step C: thread sweep
            for idx, row in enumerate(sweep_rows):
                conn.execute(
                    "INSERT INTO thread_sweep(run_id, machine, row_index, threads, "
                    "pp_median, tg_median, wall_median_s, pp_samples_json, "
                    "tg_samples_json, prompt_tokens, repeats, server_ready_s) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        machine,
                        idx,
                        row.get("threads"),
                        row.get("pp_median"),
                        row.get("tg_median"),
                        row.get("wall_median_s"),
                        json.dumps(row.get("pp_samples")),
                        json.dumps(row.get("tg_samples")),
                        row.get("prompt_tokens"),
                        row.get("repeats"),
                        row.get("server_ready_s"),
                    ),
                )
                add_baseline(
                    conn, machine, model_name, quant, row.get("threads"), 1,
                    "tg_tok_s", row.get("tg_median"), "tok/s", 0,
                    "bench_result_thread_sweep", disp_result, None,
                    note=(
                        f"role={role}; step-C sweep point t={row.get('threads')}; "
                        f"pp_median={row.get('pp_median')}; "
                        f"wall_median_s={row.get('wall_median_s')}; "
                        f"repeats={row.get('repeats')}"
                    ),
                )

            # step D: concurrent runs + per-request detail
            scaling = concurrent.get("scaling") if isinstance(concurrent, dict) else None
            scaling = scaling if isinstance(scaling, dict) else {}
            factors = {}
            for factor in scaling.get("factors") or []:
                if isinstance(factor, dict) and factor.get("n") is not None:
                    factors[factor["n"]] = factor
            conc_rows = concurrent.get("rows") if isinstance(concurrent, dict) else []
            conc_threads = (
                concurrent.get("threads") if isinstance(concurrent, dict) else None
            ) or concurrent_threads
            for row in conc_rows or []:
                n = row.get("n")
                factor = factors.get(n, {})
                cur = conn.execute(
                    "INSERT INTO concurrent_runs(run_id, machine, n, "
                    "aggregate_pp_median, aggregate_tg_median, wall_median_s, "
                    "pp_samples_json, tg_samples_json, prompt_tokens, repeats, "
                    "server_ready_s, scaling_baseline_n, scaling_baseline_pp, "
                    "scaling_baseline_tg, pp_vs_n1, tg_vs_n1, ideal_scaling) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        machine,
                        n,
                        row.get("aggregate_pp_median"),
                        row.get("aggregate_tg_median"),
                        row.get("wall_median_s"),
                        json.dumps(row.get("pp_samples")),
                        json.dumps(row.get("tg_samples")),
                        row.get("prompt_tokens"),
                        row.get("repeats"),
                        row.get("server_ready_s"),
                        scaling.get("baseline_n"),
                        scaling.get("baseline_pp"),
                        scaling.get("baseline_tg"),
                        factor.get("pp_vs_n1"),
                        factor.get("tg_vs_n1"),
                        factor.get("ideal"),
                    ),
                )
                conc_run_id = cur.lastrowid
                for item in row.get("per_request") or []:
                    conn.execute(
                        "INSERT INTO concurrent_per_request(conc_run_id, run_id, "
                        "machine, n, request_index, prompt_per_second, "
                        "predicted_per_second, wall_seconds, prompt_tokens, "
                        "predicted_tokens) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (
                            conc_run_id,
                            run_id,
                            machine,
                            n,
                            item.get("index"),
                            item.get("prompt_per_second"),
                            item.get("predicted_per_second"),
                            item.get("wall_seconds"),
                            item.get("prompt_tokens"),
                            item.get("predicted_tokens"),
                        ),
                    )
                add_baseline(
                    conn, machine, model_name, quant, conc_threads, n,
                    "aggregate_tg_tok_s", row.get("aggregate_tg_median"), "tok/s", 0,
                    "bench_result_concurrent", disp_result, None,
                    note=(
                        f"role={role}; step-D n={n}; aggregate_pp_median="
                        f"{row.get('aggregate_pp_median')}; "
                        f"wall_median_s={row.get('wall_median_s')}"
                    ),
                )
                add_baseline(
                    conn, machine, model_name, quant, conc_threads, n,
                    "aggregate_pp_tok_s", row.get("aggregate_pp_median"), "tok/s", 0,
                    "bench_result_concurrent_pp", disp_result, None,
                    note=f"role={role}; step-D n={n}; aggregate pp (prefill) median",
                )

            artifact_upsert(
                conn, result_path, "json-data",
                f"bench/microbench.py result (role={role}, status={status})",
            )
    finally:
        conn.close()

    return {
        "run_key": run_key,
        "role": role,
        "machine": machine,
        "status": status,
        "sweep_rows": len(sweep_rows),
        "concurrent_rows": len(conc_rows or []),
    }


# ---------------------------------------------------------------------------
# prehoc (prehoc/designs.json + prehoc/sim_results.json)
# ---------------------------------------------------------------------------

def _dget(d, *keys, default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if cur is not None else default


def _design_row(entry, source_path):
    """Map one prehoc/designs.json entry to a flat bundle_designs row dict."""
    cov = entry.get("coverage") or {}
    perl = cov.get("per_layer_expert_coverage") or {}
    mult = entry.get("multiplicity") or {}
    bal = entry.get("balance") or {}
    l2 = entry.get("lambda2") or {}
    l3 = entry.get("lambda3") or {}
    dist = entry.get("distinctness") or {}
    ram = entry.get("ram") or {}
    pkg = entry.get("packaging") or {}
    design_id = entry.get("id") or (
        f"{entry.get('construction')}_K{entry.get('K')}_B{entry.get('B')}_m{entry.get('m')}"
    )
    return {
        "design_id": design_id,
        "source_path": source_path,
        "construction": entry.get("construction"),
        "k": entry.get("K"),
        "b": entry.get("B"),
        "m": entry.get("m"),
        "v": entry.get("v"),
        "layers": entry.get("layers"),
        "replication_r": entry.get("replication_r"),
        "shortlisted": _int_bool(entry.get("shortlisted")),
        "pareto_frontier": _int_bool(entry.get("pareto_frontier")),
        "expert_coverage_fraction": cov.get("expert_coverage_fraction"),
        "covered_experts": cov.get("covered_experts"),
        "uncovered_experts_per_layer": cov.get("uncovered_experts_per_layer"),
        "layer_fully_covered": _int_bool(cov.get("layer_fully_covered")),
        "pair_coverage_fraction": cov.get("pair_coverage_fraction"),
        "triple_coverage_fraction": cov.get("triple_coverage_fraction"),
        "per_layer_cells": perl.get("cells"),
        "per_layer_cells_ge1": perl.get("cells_ge1"),
        "per_layer_cells_ge1_fraction": perl.get("cells_ge1_fraction"),
        "per_layer_count_min": perl.get("count_min"),
        "per_layer_count_mean": perl.get("count_mean"),
        "per_layer_count_max": perl.get("count_max"),
        "mult_min": mult.get("min"),
        "mult_mean": mult.get("mean"),
        "mult_max": mult.get("max"),
        "mult_std": mult.get("std"),
        "balance_max_over_mean": bal.get("max_over_mean"),
        "multiplicity_std": bal.get("multiplicity_std"),
        "pair_max_over_mean_all": bal.get("pair_max_over_mean_all"),
        "pair_max_over_mean_covered": bal.get("pair_max_over_mean_covered"),
        "lambda2_total_incidences": l2.get("total_incidences"),
        "lambda2_min_all": l2.get("min_all"),
        "lambda2_mean_all": l2.get("mean_all"),
        "lambda2_max_all": l2.get("max_all"),
        "lambda2_min_covered": l2.get("min_covered"),
        "lambda2_mean_covered": l2.get("mean_covered"),
        "lambda2_max_covered": l2.get("max_covered"),
        "lambda2_covered_pairs": l2.get("covered_pairs"),
        "lambda2_covered_fraction": l2.get("covered_fraction"),
        "lambda2_universe_pairs": l2.get("universe_pairs"),
        "lambda3_total_incidences": l3.get("total_incidences"),
        "lambda3_min_all": l3.get("min_all"),
        "lambda3_mean_all": l3.get("mean_all"),
        "lambda3_max_all": l3.get("max_all"),
        "lambda3_min_covered": l3.get("min_covered"),
        "lambda3_mean_covered": l3.get("mean_covered"),
        "lambda3_max_covered": l3.get("max_covered"),
        "lambda3_covered_triples": l3.get("covered_triples"),
        "lambda3_covered_fraction": l3.get("covered_fraction"),
        "lambda3_universe_triples": l3.get("universe_triples"),
        "blocks_distinct": _int_bool(dist.get("blocks_distinct")),
        "bundles_distinct": _int_bool(dist.get("bundles_distinct")),
        "distinct_blocks": dist.get("distinct_blocks"),
        "duplication_factor": ram.get("duplication_factor"),
        "ram_duplication_factor": ram.get("ram_duplication_factor"),
        "total_resident_expert_copies": ram.get("total_resident_expert_copies"),
        "layer_resident_bytes": ram.get("layer_resident_bytes"),
        "total_resident_bytes": ram.get("total_resident_bytes"),
        "base_expert_copies": ram.get("base_expert_copies"),
        "base_expert_bytes": ram.get("base_expert_bytes"),
        "expert_bytes": ram.get("expert_bytes"),
        "expert_bytes_is_estimate": _int_bool(ram.get("expert_bytes_is_estimate")),
        "layer_span_m": pkg.get("layer_span_m"),
        "layer_groups": pkg.get("layer_groups"),
        "group_sizes_json": json.dumps(pkg.get("group_sizes")),
        "physical_bundles": pkg.get("physical_bundles"),
        "min_layers_per_bundle": pkg.get("min_layers_per_bundle"),
        "max_layers_per_bundle": pkg.get("max_layers_per_bundle"),
        "experts_per_bundle_avg": pkg.get("experts_per_bundle_avg"),
        "expert_copies_per_bundle_min": pkg.get("expert_copies_per_bundle_min"),
        "expert_copies_per_bundle_max": pkg.get("expert_copies_per_bundle_max"),
        "bytes_per_bundle_avg": pkg.get("bytes_per_bundle_avg"),
        "bundle_granularity_bytes": pkg.get("bundle_granularity_bytes"),
        "total_resident_bytes_check": pkg.get("total_resident_bytes_check"),
    }


def _mean(values):
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _max(values):
    vals = [float(v) for v in values if v is not None]
    return max(vals) if vals else None


def _stat(cell, metric, field):
    sub = cell.get(metric)
    if not isinstance(sub, dict):
        return None
    return sub.get(field)


def _sim_design_id(design):
    """Canonical design_id shared by designs.json and sim_results.json.

    designs.json entries use id = "{construction}_K{K}_B{B}_m{m}"; sim_results
    entries carry a suffixed replication label (e.g. "_r1.0"). Normalizing to
    the canonical key lets sim_* rows reference bundle_designs(design_id).
    """
    construction = design.get("construction")
    k, b, m = design.get("K"), design.get("B"), design.get("m")
    if None not in (construction, k, b, m):
        return f"{construction}_K{k}_B{b}_m{m}"
    return design.get("design_id") or design.get("id")


def ingest_prehoc(db_path, designs_path=None, sim_path=None,
                  designs_source=None, sim_source=None, source_note=None):
    """Ingest prehoc/designs.json + prehoc/sim_results.json.

    Replaces all bundle_designs / sim_* rows so a regenerated prehoc file
    (e.g. with Q4_K_S expert_bytes=1,654,784) supersedes earlier values.
    Waits 60 s and retries once on a JSON parse race.

    `designs_source` / `sim_source` optionally override the stored source_path
    label (e.g. when bytes come from a branch blob temp copy of
    prehoc/designs.json); `source_note` is appended to the artifact note for
    provenance (e.g. branch + commit).
    """
    designs_path = Path(designs_path or (REPO_ROOT / "prehoc" / "designs.json"))
    sim_path = Path(sim_path or (REPO_ROOT / "prehoc" / "sim_results.json"))
    designs = _load_json_retry(designs_path)
    sim = _load_json_retry(sim_path)
    entries = designs.get("entries") if isinstance(designs, dict) else designs
    if not isinstance(entries, list):
        raise ValueError(f"unexpected designs.json structure in {designs_path}")
    if not isinstance(sim, dict):
        raise ValueError(f"unexpected sim_results.json structure in {sim_path}")

    disp_designs = designs_source or display_path(designs_path)
    disp_sim = sim_source or display_path(sim_path)
    artifact_suffix = f"; {source_note}" if source_note else ""
    now = now_utc()

    conn = connect(db_path)
    try:
        with conn:
            artifact_upsert(
                conn, designs_path, "json-data",
                "prehoc bundle design sweep" + artifact_suffix,
                display=disp_designs,
            )
            artifact_upsert(
                conn, sim_path, "json-data",
                "prehoc chooser simulation results" + artifact_suffix,
                display=disp_sim,
            )

            conn.execute("DELETE FROM sim_summary")
            conn.execute("DELETE FROM sim_worst_case")
            conn.execute("DELETE FROM sim_rows_per_expert")
            conn.execute("DELETE FROM sim_cells")
            conn.execute("DELETE FROM sim_designs")
            conn.execute("DELETE FROM sim_meta")
            conn.execute("DELETE FROM bundle_designs")

            design_count = 0
            for entry in entries:
                row = _design_row(entry, disp_designs)
                conn.execute(
                    "INSERT INTO bundle_designs (%s) VALUES (%s)"
                    % (",".join(row), ",".join("?" for _ in row)),
                    [row[k] for k in row],
                )
                design_count += 1

            meta = sim.get("meta") or {}
            for key, value in meta.items():
                conn.execute(
                    "INSERT INTO sim_meta(meta_key, value_json, source_path, ingested_at) "
                    "VALUES (?,?,?,?)",
                    (key, json.dumps(value, sort_keys=True), disp_sim, now),
                )

            sim_designs = sim.get("designs") or []
            cell_count = 0
            summary_acc = {}
            for sd in sim_designs:
                dd = sd.get("design") or {}
                design_id = _sim_design_id(dd)
                conn.execute(
                    "INSERT INTO sim_designs(design_id, source_path, construction, k, b, m, "
                    "replication_r, full_coverage, expert_bytes, trials, seed) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        design_id,
                        disp_sim,
                        dd.get("construction"),
                        dd.get("K"),
                        dd.get("B"),
                        dd.get("m"),
                        dd.get("replication_r"),
                        _int_bool(dd.get("full_coverage")),
                        dd.get("expert_bytes"),
                        sd.get("trials"),
                        sd.get("seed"),
                    ),
                )
                for cell_key, cell in (sd.get("by_prior_n_policy") or {}).items():
                    parts = cell_key.split("|")
                    if len(parts) != 3:
                        continue
                    prior = parts[0]
                    n_val = int(parts[1].split("=")[1])
                    policy = parts[2]
                    row = {
                        "design_id": design_id,
                        "prior": prior,
                        "n": n_val,
                        "policy": policy,
                        "trials": cell.get("trials"),
                        "bundles_touched_mean": _stat(cell, "bundles_touched", "mean"),
                        "bundles_touched_max": _stat(cell, "bundles_touched", "max"),
                        "scattered_experts_mean": _stat(cell, "scattered_experts", "mean"),
                        "units_touched_mean": _stat(cell, "units_touched", "mean"),
                        "rounds_mean": _stat(cell, "rounds", "mean"),
                        "rounds_max": _stat(cell, "rounds", "max"),
                        "working_set_bytes_mean": _stat(cell, "working_set_bytes", "mean"),
                        "useful_bytes_mean": _stat(cell, "useful_bytes", "mean"),
                        "padding_bytes_mean": _stat(cell, "padding_bytes", "mean"),
                        "working_set_vs_flat_mean": _stat(cell, "working_set_vs_flat", "mean"),
                        "working_set_vs_flat_max": _stat(cell, "working_set_vs_flat", "max"),
                        "hot_bundle_row_fraction_mean": _stat(
                            cell, "hot_bundle_row_fraction", "mean"),
                        "uncovered_experts_mean": _stat(cell, "uncovered_experts", "mean"),
                        "uncovered_rows_mean": _stat(cell, "uncovered_rows", "mean"),
                        "expert_rows_computed_mean": _stat(
                            cell, "expert_rows_computed", "mean"),
                        "rows_per_touched_unit_mean": _stat(
                            cell, "rows_per_touched_unit", "mean"),
                        "stats_json": json.dumps(cell, sort_keys=True),
                        "source_path": disp_sim,
                    }
                    conn.execute(
                        "INSERT INTO sim_cells (%s) VALUES (%s)"
                        % (",".join(row), ",".join("?" for _ in row)),
                        [row[k] for k in row],
                    )
                    cell_count += 1
                    summary_acc.setdefault((design_id, policy), []).append({
                        "bundles_mean": row["bundles_touched_mean"],
                        "bundles_max": row["bundles_touched_max"],
                        "rounds_mean": row["rounds_mean"],
                        "rounds_max": row["rounds_max"],
                        "wset_mean": row["working_set_vs_flat_mean"],
                        "wset_max": row["working_set_vs_flat_max"],
                        "hot_mean": row["hot_bundle_row_fraction_mean"],
                        "padding_mean": row["padding_bytes_mean"],
                        "uncovered_mean": row["uncovered_experts_mean"],
                    })

                for rk, rv in (sd.get("rows_per_expert") or {}).items():
                    parts = rk.split("|")
                    if len(parts) != 2:
                        continue
                    prior = parts[0]
                    n_val = int(parts[1].split("=")[1])
                    conn.execute(
                        "INSERT INTO sim_rows_per_expert(design_id, prior, n, trials, "
                        "mean_distinct_experts, min_distinct_experts, max_distinct_experts, "
                        "mean_rows_per_expert, max_rows_per_expert, "
                        "mean_fraction_experts_with_1_row, "
                        "mean_fraction_rows_on_1row_experts, "
                        "theoretical_max_distinct_experts, "
                        "theoretical_max_rows_per_expert, histogram_fraction_json, "
                        "raw_json, source_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            design_id,
                            prior,
                            n_val,
                            rv.get("trials"),
                            rv.get("mean_distinct_experts"),
                            rv.get("min_distinct_experts"),
                            rv.get("max_distinct_experts"),
                            rv.get("mean_rows_per_expert"),
                            rv.get("max_rows_per_expert"),
                            rv.get("mean_fraction_experts_with_1_row"),
                            rv.get("mean_fraction_rows_on_1row_experts"),
                            rv.get("theoretical_max_distinct_experts"),
                            rv.get("theoretical_max_rows_per_expert"),
                            json.dumps(rv.get("histogram_fraction")),
                            json.dumps(rv, sort_keys=True),
                            disp_sim,
                        ),
                    )

                for wk, wv in (sd.get("theoretical_worst_case") or {}).items():
                    try:
                        n_val = int(wk)
                    except (TypeError, ValueError):
                        continue
                    conn.execute(
                        "INSERT INTO sim_worst_case(design_id, n, "
                        "flat_working_set_bytes_max, bundle_bundles_touched_max, "
                        "bundle_rounds_max, bundle_working_set_bytes_max, "
                        "full_coverage_design, raw_json, source_path) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            design_id,
                            n_val,
                            wv.get("flat_working_set_bytes_max"),
                            wv.get("bundle_bundles_touched_max"),
                            wv.get("bundle_rounds_max"),
                            wv.get("bundle_working_set_bytes_max"),
                            _int_bool(wv.get("full_coverage_design")),
                            json.dumps(wv, sort_keys=True),
                            disp_sim,
                        ),
                    )

            summary_count = 0
            for (design_id, policy), vals in summary_acc.items():
                padding_mean = _mean(v["padding_mean"] for v in vals)
                row = {
                    "design_id": design_id,
                    "policy": policy,
                    "cell_count": len(vals),
                    "bundles_mean": _mean(v["bundles_mean"] for v in vals),
                    "bundles_max": _max(v["bundles_max"] for v in vals),
                    "rounds_mean": _mean(v["rounds_mean"] for v in vals),
                    "rounds_max": _max(v["rounds_max"] for v in vals),
                    "wset_vs_flat_mean": _mean(v["wset_mean"] for v in vals),
                    "wset_vs_flat_max": _max(v["wset_max"] for v in vals),
                    "hot_fraction_mean": _mean(v["hot_mean"] for v in vals),
                    "padding_bytes_mean": padding_mean,
                    "padding_mib_mean": (
                        padding_mean / (1024.0 * 1024.0)
                        if padding_mean is not None else None
                    ),
                    "uncovered_mean": _mean(v["uncovered_mean"] for v in vals),
                    "source_path": disp_sim,
                }
                conn.execute(
                    "INSERT INTO sim_summary (%s) VALUES (%s)"
                    % (",".join(row), ",".join("?" for _ in row)),
                    [row[k] for k in row],
                )
                summary_count += 1
    finally:
        conn.close()
    return {
        "designs": design_count,
        "sim_cells": cell_count,
        "sim_summary": summary_count,
    }


# ---------------------------------------------------------------------------
# seed (curated machines / models / recipes / baselines / facts / artifacts)
# ---------------------------------------------------------------------------

def _quote_ok(text, quote):
    return quote in text or quote in text.replace("\r\n", "\n")


def _seed_facts(repo_root):
    """Curated (topic, machine, source_path, verbatim_quote, note) tuples."""
    return [
        # --- docs/knowledge.md ---
        ("mixed_quant_iq3", None, "docs/knowledge.md",
         "- **IQ3_XXS** (3.25 bpw, main shard 15.54 GB) — expert tensors IQ3_S/IQ2_*, expensive codebook dequant.",
         "IQ3_XXS model label; expert tensors are per-layer mixed, not uniform IQ3_XXS."),
        ("mixed_quant_q4ks", None, "docs/knowledge.md",
         "- **Q4_K_S** (4.50 bpw, main shard 20.92 GB = **+35% bytes**) — expert tensors IQ4_XS + Q4_K, cheap dequant.",
         "Locked V1 Q4_K_S model; mixed expert tensor types IQ4_XS + Q4_K."),
        ("locked_baselines_knowledge", None, "docs/knowledge.md",
         "**Locked V1 baselines (Q4_K_S): llm2 41.4 @ -t12 · vps 33.5 @ -t12.**",
         "Rounded locked V1 baselines (knowledge.md)."),
        ("dram_bw_knowledge", None, "docs/knowledge.md",
         "DRAM read BW (measured): llm2 ~39 GB/s · vps ~19 GB/s.",
         "Approximate DRAM bandwidth source variant (~ rounded)."),
        ("flags_knowledge", None, "docs/knowledge.md",
         "Flags: `-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none --parallel 1`.",
         "Locked flags including --parallel 1 suffix variant."),
        ("f16c_irrelevant", None, "docs/knowledge.md",
         "- **F16C was irrelevant**: FP32/llamafile-off rebuild → no change; KV dtype (`q8_0`/`f32`) → no change.",
         "F16C/compile and KV dtype experiments showed no effect."),
        ("quant_crossover", None, "docs/knowledge.md",
         "- **Quant flips the ranking**: Q4_K_S vs IQ3_XXS = **+39% on llm2 (@ -t12)** but **−8% (@ -t12) / −15% (@ -t24) on vps**.",
         "Quant choice flips by machine."),
        ("quant_crossover_threads", None, "docs/knowledge.md",
         "- **On vps the winner depends on threads**: Q4 wins at -t1 (13.1 vs 7.6), IQ wins at -t12/-t24 (36.3/37.6 vs 33.5/31.8). A single-machine data-vs-compute crossover.",
         "vps thread-dependent crossover."),
        ("f16c_red_herring", None, "docs/knowledge.md",
         "- **F16C is a red herring.** FP16→FP32 uses a 256 KB lookup table even on F16C CPUs (PR #30343, present in our commit); IQ quants dequantize in the integer domain. There is no \"skip F16\" flag.",
         "Root cause: no skip-F16 flag; F16C is not the bottleneck."),
        ("llm2_avx_only_compute", "rig-a", "docs/knowledge.md",
         "- **llm2's real limit = AVX-only (no AVX2/FMA) on the IQ codebook dequant.** Proof: at -t1, x is nearly tied (7.8 vs 7.6) despite llm2 having 2× DRAM BW → per-core *compute-bound*, not bandwidth-bound.",
         "llm2 compute-bound on IQ codebook dequant."),
        ("q4ks_cheap_dequant", None, "docs/knowledge.md",
         "- **Q4_K_S experts (IQ4_XS + Q4_K) dequantize cheaply** → compute-bound llm2 frees up (+39%); bandwidth-bound vps pays for +35% bytes (−8 to −15%).",
         "Cheap dequant benefits compute-bound llm2, hurts bandwidth-bound vps."),
        ("data_vs_compute_crossover", None, "docs/knowledge.md",
         "- The machines sit on **opposite sides of the data-vs-compute crossover**; on vps, thread count moves the crossover point.",
         "Machines on opposite sides of crossover."),
        ("lesson_dequant_dominates", None, "docs/knowledge.md",
         "1. **Dequant kernel cost** — not AVX2/F16C flags — dominates quantized MoE decode on these CPUs.",
         "Lesson 1."),
        ("lesson_quant_machine_thread", None, "docs/knowledge.md",
         "2. **Quant choice is machine- AND thread-dependent** (it sets the crossover). \"More bits = slower\" is false when compute-bound.",
         "Lesson 2."),
        ("fair_baseline", None, "docs/knowledge.md",
         "3. **Fair baseline = best unmodified config per machine**, within the V1 quant.",
         "Lesson 3 / locked V1 baseline rule."),
        ("router_premise_bandwidth", None, "docs/knowledge.md",
         "4. The router's premise (reuse pre-packed expert bytes) pays off only when **bandwidth-bound** → V1 evaluates on Q4 (data-heavy), not IQ (compute-heavy).",
         "Lesson 4: router thesis requires bandwidth-bound regime."),
        ("v1_decision_q4ks", None, "docs/knowledge.md",
         "- **Both machines use Q4_K_S.** IQ quants deferred to V2.",
         "Locked V1 quant decision."),
        ("v1_decision_q4ks_rationale", None, "docs/knowledge.md",
         "- Note: vps's *fastest* unmodified config is IQ3_XXS (37.6 @ -t24), but Q4 is chosen **deliberately** (not for speed) to put the workload in the bandwidth-bound regime where the router's thesis applies.",
         "Q4_K_S chosen deliberately on vps despite IQ3_XXS being faster."),
        ("n_gt_1_harness_not_defined", None, "docs/knowledge.md",
         "- Metric `x` = single-request predicted_per_second; success = aggregate TG (n concurrent) beats same-`n` unmodified baseline; linear `n·x` is aspiration only. (The n>1 measurement harness is not yet defined.)",
         "At knowledge.md time the n>1 measurement harness was not yet defined; bench/microbench.py step D later implements n=1/2/4."),

        # --- docs/orchestration.md ---
        ("flag_fix_lm_none", None, "docs/orchestration.md",
         "- Flag fix (both machines): `--no-mmap` does NOT exist in 333ab2e → `-lm none` (semantic equivalent).",
         "Flag compatibility fix for commit 333ab2e."),
        ("ngram_unused_baseline", None, "docs/orchestration.md",
         "Finding: `--ple` accepted but ngram shard tensors 'unused' → baseline is no-ngram/no-spec",
         "D2 baseline note: --ple accepted but ngram tensors unused; no-spec/MTP off."),
        ("ab_llm2_q4ks", "rig-a", "docs/orchestration.md",
         "x = 39.50 @-t6, 41.64 @-t12 -> **+39%/+40% vs IQ3_XXS (28.42/29.73)**. User's 'more weights -> BW-bound' intuition CONFIRMED (and bigger than the predicted 'wash').",
         "llm2 Q4_K_S A/B intermediate numbers."),
        ("ab_vps_q4ks_slower", "rig-b", "docs/orchestration.md",
         "Q4_K_S @-t24 = 31.46 (-16.4% vs 37.61); @-t12 = 33.56. Same-session IQ3 control: 37.13@-t24, 38.72@-t12.",
         "vps Q4_K_S A/B slower; same-session IQ3 control."),
        ("symmetric_crossover", None, "docs/orchestration.md",
         "Symmetric crossover CONFIRMED: llm2 (compute-bound) +40%, vps (BW-bound) -13~16%.",
         "Symmetric crossover confirmation."),
        ("locked_resweep_vps", "rig-b", "docs/orchestration.md",
         "- vps: -t1 13.12 / -t6 32.27 / -t12 33.52 (best) / -t16 32.65 / -t24 31.80. **LOCK: 33.52 @ -t12.**",
         "Clean re-sweep locked vps baseline."),
        ("locked_resweep_llm2", "rig-a", "docs/orchestration.md",
         "- llm2: -t1 13.76 / -t6 38.59 / -t12 41.39 (best). **LOCK: 41.39 @ -t12.**",
         "Clean re-sweep locked llm2 baseline."),
        ("ht_hurts_vps", "rig-b", "docs/orchestration.md",
         "- vps -t12 > -t24 (HT hurts on BW-bound box) confirmed clean.",
         "HT hurts vps at -t24."),
        ("phase1_quant_insight", None, "docs/orchestration.md",
         "- Insight (for Phase 1 eval): quant sets the data/compute crossover. Router wins on DATA reuse -> needs BW-bound regime.",
         "Quant sets crossover; Phase 1 needs BW-bound regime."),
        ("fidelity_axis_insight", None, "docs/orchestration.md",
         "Fidelity axis: FP16 > Q8_0 > Q4_K_S > IQ3_XXS. Likely eval quant for Phase 1 = Q8_0 (1 B/weight, trivial dequant) or Q4_K.",
         "Phase 1 quant thoughts."),
        ("kv_no_effect", None, "docs/orchestration.md",
         "- B (KV q8/f32): DONE. `-ctk q8_0 -ctv q8_0` / `f32` = no effect (within noise: -0.8/-0.3 pps @-t6).",
         "KV dtype experiment B."),
        ("kv_f16c_closed", None, "docs/orchestration.md",
         "KV pool only 80 MiB f16 at 4K ctx -> not a bottleneck. F16C thread fully closed.",
         "F16C investigation closed."),
        ("bartowski_rejected", None, "docs/orchestration.md",
         "- Q4_K_S chosen over bartowski Q4_K_M (bartowski is single 37GB file w/ embedded q5_0 PLE -> confound).",
         "Why Q4_K_S rather than bartowski Q4_K_M."),
        ("d2_baselines", None, "docs/orchestration.md",
         "- [x] Baselines measured (D2): vps 37.77 tok/s; llm2 28.34 tok/s (both sm_75, -lm none, -ncmoe 22, no-ngram, MTP off).",
         "Initial D2 IQ3_XXS baselines before Q4_K_S A/B."),
        ("baseline_gap_no_defect", None, "docs/orchestration.md",
         "Only compile diff = F16C (vps has it, llm2 doesn't — hardware boundary, not dropped flag).",
         "No build/config defect; only compile diff is F16C hardware boundary."),
        ("dram_bw_orchestration", None, "docs/orchestration.md",
         "Raw DRAM read BW: llm2 39.24 GB/s vs vps 19.34 GB/s (llm2 2.03x faster).",
         "DRAM bandwidth source variant in orchestration investigation."),
        ("x_vs_t_investigation", None, "docs/orchestration.md",
         "- x vs -t: llm2 7.78(-t1)/28.42(-t6)/29.73(-t12); vps 7.63(-t1)/36.34(-t12)/37.61(-t24).",
         "Investigation IQ3_XXS thread sweeps."),
        ("single_thread_tied", None, "docs/orchestration.md",
         "- Single-thread x is TIED (7.78 vs 7.63) despite 2x BW gap -> per-core compute/latency bound, not BW.",
         "Single-thread tied despite 2x BW."),
        ("thread_scaling_compute_bound", None, "docs/orchestration.md",
         "- Thread scaling compute-bound: 3.65x (llm2 1->6), 4.77x (vps 1->12); HT adds only +4.6%/+3.5%.",
         "Thread scaling numbers."),
        ("vps_win_cores", "rig-b", "docs/orchestration.md",
         "- vps win = 12 vs 6 physical cores (2x cores -> 1.27x tokens; vps 12-core parallel eff ~40%, BW-starved).",
         "vps advantage explained by physical core count."),
        ("user_claim_refuted", None, "docs/orchestration.md",
         "- User claim 'BW-bound / threads don't matter' REFUTED at n=1 (compute-bound); TRUE only in high-concurrency regime.",
         "n=1 is compute-bound; BW-bound claim only high concurrency."),

        # --- reports/recon-rig-a.md ---
        ("llm2_ram_speed_unverified", "rig-a", "reports/recon-rig-a.md",
         "- **RAM type / speed: NOT VERIFIED on-box.** `sudo -n dmidecode -t 17` -> `sudo: interactive authentication is required`; `/sys/firmware/dmi/tables/DMI` is `-r-------- root root` (`Permission denied`); `lshw` not installed. Platform inference only: i7-3930K is LGA2011/X79, DDR3 quad-channel, official max DDR3-1600. Do not quote a number as measured.",
         "llm2 DRAM type/speed unverified."),
        ("iq3_mixed_quant_llm2", None, "reports/recon-rig-a.md",
         "- Across 41 blocks: 911 tensors in part 1, types: Q6_K 10, BF16 78, F32 335, Q4_K 31, IQ3_S 66, Q8_0 280, IQ2_XXS 11, IQ4_XS 20, IQ1_M 2, Q5_K 37, IQ2_XS 9, IQ2_S 22, IQ3_XXS 10.",
         "IQ3_XXS GGUF shard 1 has 911 tensors, per-layer mixed quant types."),
        ("iq3_expert_bytes_total", None, "reports/recon-rig-a.md",
         "- **Total expert bytes = 12,561,940,480 B = 11.70 GiB** over 41 blocks. Excluding MTP block 40:",
         "IQ3_XXS total expert bytes 41 blocks; excludes blk.40 next line."),
        ("iq3_expert_bytes_40layers", None, "reports/recon-rig-a.md",
         "**12,108,955,648 B = 11.28 GiB** over the 40 main MoE layers.",
         "IQ3_XXS total expert bytes over 40 main MoE layers."),
        ("iq3_expert_bytes_layer0", None, "reports/recon-rig-a.md",
         "- Per-expert 3-matrix size: layer 0 = **991,232 B (0.945 MiB)**",
         "IQ3_XXS blk.0 per-expert size min."),
        ("iq3_expert_bytes_mean", None, "reports/recon-rig-a.md",
         "Mean over the 40 main layers = **1,182,515 B (1.13 MiB)**.",
         "IQ3_XXS mean per-expert bytes over 40 main layers."),
        ("iq3_per_layer_range", None, "reports/recon-rig-a.md",
         "- Per-layer expert bytes: min 178 MiB (blk.1, IQ1_M+IQ2_XXS), max 330 MiB (IQ3_S×3), blk.0 = 242.0 MiB.",
         "IQ3_XXS per-layer expert bytes range."),

        # --- reports/recon-rig-b.md ---
        ("vps_ram_speed_unverified", "rig-b", "reports/recon-rig-b.md",
         "- DIMM type/speed unreadable (no passwordless sudo; `sudo -n -l` grants only smartctl + a forgejo cat).",
         "vps DRAM type/speed unverified."),
        ("iq3_mixed_quant_vps", None, "reports/recon-rig-b.md",
         "- Quant is **per-layer mixed**: IQ3_S 60.6% (7.09 GiB), IQ2_S 15.1%, IQ3_XXS 8.2% (only 10/123 expert",
         "IQ3_XXS label is per-layer mixed; sentence continues on next line with remaining percentages."),
        ("iq3_mixed_quant_vps_cont", None, "reports/recon-rig-b.md",
         "tensors), IQ2_XXS 6.1%, IQ2_XS 5.6%, Q4_K 3.6% (blk.40 MTP), IQ1_M 0.9%.",
         "Continuation of per-layer quant distribution (IQ2_XXS 6.1%, IQ2_XS 5.6%, Q4_K 3.6%, IQ1_M 0.9%)."),
        ("iq3_expert_bytes_vps", None, "reports/recon-rig-b.md",
         "- Expert bytes total 11.699 GiB (41 blocks) / 11.277 GiB (40 main layers); avg 1,182,515 B/expert",
         "IQ3_XXS expert bytes reference from vps recon."),
        ("iq3_expert_bytes_range_vps", None, "reports/recon-rig-b.md",
         "(~1.13 MiB), range 0.945 (blk.0) – 1.289 MiB (blk.7 all-IQ3_S); 178–330 MiB/layer.",
         "IQ3_XXS per-expert range 0.945-1.289 MiB, per-layer 178-330 MiB."),

        # --- reports/phase0-designs.md ---
        ("phase0_designs_prehoc_status", None, "reports/phase0-designs.md",
         "Status: generated pre-hoc analysis. All numbers are combinatorial/model estimates, not throughput measurements.",
         "Workstream A pre-hoc status; not throughput measurements."),
        ("phase0_model_vector", None, "reports/phase0-designs.md",
         "- Model vector: Qwen4-35B-A3B MoE — 40 decoder layers, 256 routed experts/layer, top-8 routed experts per token per layer (+1 shared expert, which bundles do NOT cover), hidden=2048, intermediate=512.",
         "Model vector used by prehoc."),
        ("phase0_expert_bytes_measured", None, "reports/phase0-designs.md",
         "`expert_bytes` = 1,654,784 B/expert — **measured**",
         "Prehoc now uses measured Q4_K_S expert_bytes (not an IQ3_XXS estimate); the report line continues with 'from Q4_K_S GGUF tensor metadata'."),
        ("phase0_full_expert_set_bytes", None, "reports/phase0-designs.md",
         "A full un-duplicated routed-expert set costs 15.78 GiB (16,944,988,160 B).",
         "Full un-duplicated 40-layer routed-expert set at Q4_K_S bytes."),
        ("phase0_designs_limitation", None, "reports/phase0-designs.md",
         "- `expert_bytes` is measured from Q4_K_S GGUF tensor metadata",
         "Workstream A RAM scaling limitation; line continues '(mean over the 40 main MoE layers); RAM numbers scale linearly with expert_bytes'."),
        ("phase0_pareto_frontier", None, "reports/phase0-designs.md",
         "The frontier is the `r=1,2,4,8` staircase with K=64 and the best construction at each step.",
         "Pareto frontier shape."),

        # --- reports/phase0-sim.md ---
        ("phase0_sim_prehoc_status", None, "reports/phase0-sim.md",
         "Status: generated pre-hoc simulation. Synthetic routing priors and a working-set model only — no model traces, no hardware measurements.",
         "Workstream B pre-hoc status; synthetic priors only."),
        ("phase0_sim_expert_bytes", None, "reports/phase0-sim.md",
         "`expert_bytes` = 1,654,784 B (measured from Q4_K_S GGUF tensor metadata).",
         "Simulation uses measured Q4_K_S expert_bytes."),
        ("phase0_sim_key_finding_exact_routing", None, "reports/phase0-sim.md",
         "1. **Exact routing never reads more useful bytes than flat** — useful bytes are identical by construction; the bundle model's cost is contiguous-span padding `touched_bundles*K*expert_bytes` plus chooser rounds, and its potential gain is fewer/larger batched GEMMs and fewer scattered reads (to be measured in workstream C), not fewer bytes.",
         "Key simulation finding 1."),
        ("phase0_sim_not_throughput", None, "reports/phase0-sim.md",
         "These are the model-level shortlist pairs; they are not throughput claims.",
         "Shortlist pairs are not throughput claims."),
        ("phase0_sim_limitation_synthetic", None, "reports/phase0-sim.md",
         "- Synthetic priors only; real Qwen4 routing is not mined (out of scope for v1).",
         "Workstream B routing limitation."),

        # --- reports/phase0-microbench.md (STUB) ---
        ("microbench_stub_status", None, "reports/phase0-microbench.md",
         "Status: **stub — no measurements yet.**",
         "Workstream C microbench report is a stub; no measurements yet."),
        ("microbench_results_empty", None, "reports/phase0-microbench.md",
         "> Everything in this section is intentionally empty until the orchestrator\n> gates the run. Do not fill from estimates or local developer smoke tests.",
         "Results section intentionally empty; do not cite estimates as measurements."),
        ("microbench_iq3_estimate_limitation", None, "reports/phase0-microbench.md",
         "- IQ3_XXS expert byte size is derived from the format (3.0625 bpw) and still\n  an estimate until confirmed from GGUF metadata.",
         "Standing limitation in the stub report (superseded for Q4_K_S by measured metadata)."),

        # --- AGENTS.md ---
        ("agents_v1_concurrency", None, "AGENTS.md",
         "- V1 concurrency: `n = 1/2/4` (n=8 dropped — CUDA OOM on 11 GiB GPUs).",
         "V1 concurrency levels; n=8 dropped."),
        ("agents_locked_baselines", None, "AGENTS.md",
         "- Locked baselines (Q4_K_S): Rig A 41.39 tok/s @ `-t 12`; Rig B 33.52 tok/s @ `-t 12`; DRAM BW Rig A 39.21 / Rig B 19.53 GB/s.",
         "AGENTS.md locked baselines + DRAM BW variant (Rig A=rig-a, Rig B=rig-b)."),
        ("agents_exact_routing", None, "AGENTS.md",
         "10. Exact routing only: no skipped/extra experts; sum per-slot outputs in router order to avoid float drift.",
         "Exact routing invariant."),
        ("agents_bench_stdlib", None, "AGENTS.md",
         "16. The bench harness is stdlib-only Python with a JSON template (no pip deps, no YAML).",
         "Harness dependency rule."),
        ("agents_load_guard", None, "AGENTS.md",
         "13. Serialize shared-rig workstreams — one measurement at a time, load guard < 0.5.",
         "Measurement serialization/load guard rule."),

        # --- README.md ---
        ("readme_v1_supported_quants", None, "README.md",
         "`F16 · Q8_0 · Q6_K · Q5_K_M · Q5_K_S · Q4_K_M · Q4_K_S · Q3_K_M · Q3_K_S · Q2_K`",
         "V1 supported standard quants list."),

    ]


def seed(db_path, repo_root=REPO_ROOT):
    """Seed curated machines/models/recipes/baselines/facts from repo files."""
    repo_root = Path(repo_root)
    conn = connect(db_path)
    now = now_utc()
    counts = {}
    try:
        with conn:
            # ---------------- machines ----------------
            # host_alias = role label (rig-a / rig-b); hardware facts only, no
            # internal host names, accounts, paths or operational narrative.
            machines = [
                {
                    "host_alias": "rig-a",
                    "role_alias": "rig-a",
                    "display_name": "Rig A (i7-3930K)",
                    "cpu_model": "Intel(R) Core(TM) i7-3930K CPU @ 3.20GHz",
                    "physical_cores": 6,
                    "logical_cores": 12,
                    "avx": 1, "avx2": 0, "f16c": 0, "fma": 0,
                    "ram_gib": 60.98,
                    "ram_bytes": 63940760 * 1024,
                    "swap_gib": 31.0,
                    "numa_nodes": 1,
                    "l3_cache": "12 MiB",
                    "gpu": "NVIDIA GeForce RTX 2080 Ti",
                    "vram_gib": 11.0,
                    "vram_mib": 11264,
                    "compute_capability": "7.5",
                    "driver": "580.196.11",
                    "cuda_version": "13.0",
                    "cuda_toolkit": "12.4.131",
                    "kernel": "7.0.0-56-generic",
                    "os": "Ubuntu 26.04.1",
                    "governor": "schedutil",
                    "disk": "SSD /dev/sda4 377 GiB total",
                    "notes": (
                        "Sandy Bridge-E, AVX only (no AVX2/FMA/F16C); 6C/12T (HT); "
                        "60.98 GiB RAM; 31 GiB swap; 1 NUMA node; 12 MiB L3; "
                        "RTX 2080 Ti 11 GiB (compute capability 7.5); THP madvise; "
                        "RAM type/speed not verified."
                    ),
                    "source_path": "reports/recon-rig-a.md",
                    "updated_at": now,
                },
                {
                    "host_alias": "rig-b",
                    "role_alias": "rig-b",
                    "display_name": "Rig B (Xeon E5-2696 v2)",
                    "cpu_model": "Intel Xeon E5-2696 v2 @ 2.50 GHz",
                    "physical_cores": 12,
                    "logical_cores": 24,
                    "avx": 1, "avx2": 0, "f16c": 1, "fma": 0,
                    "ram_gib": 121.4,
                    "ram_bytes": None,
                    "swap_gib": 16.0,
                    "numa_nodes": 1,
                    "l3_cache": "30 MiB",
                    "gpu": "NVIDIA GeForce RTX 2080 Ti",
                    "vram_gib": 11.0,
                    "vram_mib": 11264,
                    "compute_capability": "7.5",
                    "driver": "580.196.11",
                    "cuda_version": "13.0",
                    "cuda_toolkit": "12.4.131",
                    "kernel": "7.0.0-48",
                    "os": "Ubuntu 26.04.1",
                    "governor": "schedutil",
                    "disk": "SSD 476.9 GiB total",
                    "notes": (
                        "Ivy Bridge-EP, AVX+F16C (no AVX2/FMA/AVX-512); 12C/24T; "
                        "121.4 GiB RAM; 16 GiB swap; 1 NUMA node; 30 MiB L3; "
                        "RTX 2080 Ti 11 GiB (compute capability 7.5); "
                        "DIMM type/speed unreadable."
                    ),
                    "source_path": "reports/recon-rig-b.md",
                    "updated_at": now,
                },
            ]
            for machine in machines:
                _upsert(conn, "machines", machine, ["host_alias"])
            counts["machines"] = 2

            # ---------------- models ----------------
            q4ks = {
                "name": MODEL_BASE_NAME,
                "quant": "Q4_K_S",
                "architecture": "qwen4exp",
                "file_type": None,
                "layers": 40,
                "block_count": 41,
                "expert_count": 256,
                "top_k": 8,
                "shared_experts": 1,
                "hidden": 2048,
                "intermediate": 512,
                "embedding_length": 2048,
                "expert_feed_forward_length": 512,
                "nextn_predict_layers": None,
                "context_length": None,
                "head_count": None,
                "head_count_kv": None,
                "key_length": None,
                "value_length": None,
                "tensor_count_shard1": 911,
                "split_count": 2,
                "expert_bytes_avg": 1654784.0,
                "expert_bytes_min": 1245184,
                "expert_bytes_max": 1769472,
                "total_expert_bytes": 16944988160,
                "total_expert_bytes_scope": "40 main MoE layers (blk.0..blk.39); excludes blk.40 MTP",
                "total_expert_bytes_40layers": 16944988160,
                "total_expert_bytes_41blocks": None,
                "per_layer_expert_bytes_min": 318767104,
                "per_layer_expert_bytes_max": 452984832,
                "per_layer_expert_bytes_mean": 423624704.0,
                "main_shard_bytes": 20924383520,
                "ple_shard_bytes": 21760487616,
                "total_load_bytes": 42684871136,
                "quantization_version": None,
                "general_name": None,
                "size_label": None,
                "imatrix_file": None,
                "imatrix_chunks_count": None,
                "expert_bytes_provenance": (
                    "task brief (Q4_K_S GGUF tensor metadata; branch "
                    "prehoc/q4ks-expert-bytes @ ec002fc measured constants): mean "
                    "1,654,784 B/expert over the 40 main MoE layers, min 1,245,184 "
                    "(blk.0 gate 344,064 + up 344,064 + down 557,056), max 1,769,472, "
                    "256 experts/layer, 3 expert tensors/layer, total main-40 expert "
                    "bytes 16,944,988,160 B; reports/phase0-designs.md reports the "
                    "measured value and a full un-duplicated set of 16,944,988,160 B"
                ),
                "extra_json": json.dumps({
                    "kv": {
                        "block_count": 41,
                        "expert_count": 256,
                        "expert_used_count": 8,
                        "embedding_length": 2048,
                        "expert_feed_forward_length": 512,
                    },
                    "shard1_bytes": 20924383520,
                    "tensor_count_shard1": 911,
                    "expert_bytes_range_bytes": [1245184, 1769472],
                    "blk0_breakdown": {
                        "gate": 344064, "up": 344064, "down": 557056,
                        "per_expert": 1245184,
                    },
                    "split_count_note": "2 from shard filename -00001-of-00002 (template path)",
                }, sort_keys=True),
                "provenance": (
                    "task brief (Q4_K_S GGUF kv/tensor metadata: shard 20,924,383,520 B, "
                    "block_count=41, expert_count=256, expert_used_count=8, "
                    "embedding_length=2048, expert_feed_forward_length=512, 911 tensors "
                    "in shard 1); branch prehoc/q4ks-expert-bytes @ ec002fc "
                    "(prehoc/constants.py measured expert bytes, per-layer min/max/mean); "
                    "reports/phase0-designs.md (measured 1,654,784 B/expert); "
                    "bench/template.json (shard paths); docs/knowledge.md (mixed expert "
                    "tensor types IQ4_XS + Q4_K)"
                ),
                "source_path": "reports/phase0-designs.md",
                "notes": (
                    "Locked V1 evaluation quant. Expert tensors are mixed per layer "
                    "(knowledge.md: Q4_K_S experts are IQ4_XS + Q4_K, cheap dequant); "
                    "the quant label is the release quant name. 911 tensors in shard 1. "
                    "Uses the shared ngram Q8_0 PLE shard via --ple."
                ),
            }
            iq3 = {
                "name": MODEL_BASE_NAME,
                "quant": "IQ3_XXS",
                "architecture": "qwen4exp",
                "file_type": 23,
                "layers": 40,
                "block_count": 41,
                "expert_count": 256,
                "top_k": 8,
                "shared_experts": 1,
                "hidden": 2048,
                "intermediate": 512,
                "embedding_length": 2048,
                "expert_feed_forward_length": 512,
                "nextn_predict_layers": 1,
                "context_length": 1048576,
                "head_count": 16,
                "head_count_kv": 2,
                "key_length": 256,
                "value_length": 256,
                "tensor_count_shard1": 911,
                "split_count": 2,
                "expert_bytes_avg": 1182515.0,
                "expert_bytes_min": 991232,
                "expert_bytes_max": 1351680,
                "total_expert_bytes": 12561940480,
                "total_expert_bytes_scope": "41 blocks including blk.40 MTP Q4_K; excluding MTP = 12,108,955,648 B",
                "total_expert_bytes_40layers": 12108955648,
                "total_expert_bytes_41blocks": 12561940480,
                "per_layer_expert_bytes_min": 186646528,
                "per_layer_expert_bytes_max": 346030080,
                "per_layer_expert_bytes_mean": 302723891.2,
                "main_shard_bytes": 15537914144,
                "ple_shard_bytes": 21760487616,
                "total_load_bytes": 37298401760,
                "quantization_version": 2,
                "general_name": "Qwen4 35B A3B GSQ-RCO",
                "size_label": "256x23B",
                "imatrix_file": "imatrix.gguf",
                "imatrix_chunks_count": 1000,
                "expert_bytes_provenance": (
                    "reports/recon-rig-a.md §4: total 12,561,940,480 B / 41 blocks "
                    "(12,108,955,648 B / 40 main layers); blk.0 991,232 B (0.945 MiB); "
                    "mean over 40 main layers 1,182,515 B (1.13 MiB); "
                    "reports/recon-rig-b.md §4: range 0.945-1.289 MiB (blk.7 all-IQ3_S "
                    "= 1,351,680 B). Label IQ3_XXS is per-layer mixed, not uniform."
                ),
                "extra_json": json.dumps({
                    "kv": {
                        "general.architecture": "qwen4exp",
                        "general.file_type": 23,
                        "general.name": "Qwen4 35B A3B GSQ-RCO",
                        "general.size_label": "256x23B",
                        "general.quantization_version": 2,
                        "quantize.imatrix.file": "imatrix.gguf",
                        "quantize.imatrix.chunks_count": 1000,
                        "block_count": 41,
                        "embedding_length": 2048,
                        "expert_count": 256,
                        "expert_used_count": 8,
                        "expert_feed_forward_length": 512,
                        "expert_shared_feed_forward_length": 512,
                        "context_length": 1048576,
                        "nextn_predict_layers": 1,
                        "attention.head_count": 16,
                        "attention.head_count_kv": 2,
                        "attention.key_length": 256,
                        "attention.value_length": 256,
                        "attention.full_attention_interval": 4,
                        "hyper_connection.count": 4,
                        "hyper_connection.low_rank": 256,
                        "ple.layers": [1],
                        "ple.ngram_size": 3,
                        "ple.heads_per_ngram": 8,
                        "split.count": 2,
                        "split.tensors.count": 912,
                    },
                    "shard1_bytes": 15537914144,
                    "shard1_tensors": 911,
                    "shard1_data_offset": 11006752,
                    "tensor_type_counts": {
                        "Q6_K": 10, "BF16": 78, "F32": 335, "Q4_K": 31,
                        "IQ3_S": 66, "Q8_0": 280, "IQ2_XXS": 11, "IQ4_XS": 20,
                        "IQ1_M": 2, "Q5_K": 37, "IQ2_XS": 9, "IQ2_S": 22,
                        "IQ3_XXS": 10,
                    },
                    "quant_distribution_vps_recon": {
                        "IQ3_S": "60.6% (7.09 GiB)", "IQ2_S": "15.1%",
                        "IQ3_XXS": "8.2% (10/123 expert tensors)", "IQ2_XXS": "6.1%",
                        "IQ2_XS": "5.6%", "Q4_K": "3.6% (blk.40 MTP)", "IQ1_M": "0.9%",
                    },
                    "blk0_tensors": {
                        "ffn_gate_exps.weight": "[2048,512,256] IQ2_XXS 69206016 B",
                        "ffn_up_exps.weight": "[2048,512,256] IQ2_XXS 69206016 B",
                        "ffn_down_exps.weight": "[512,2048,256] IQ3_S 115343360 B",
                        "ffn_gate_inp.weight": "[2048,256] F32 2097152 B",
                        "ffn_gate_shexp.weight": "[2048,512] Q8_0 1114112 B",
                    },
                    "blk40_mtp_expert_bytes": 452984832,
                    "ngram_q8_0": {
                        "path": "<models_dir>/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                        "bytes": 21760487616,
                        "tensor": "per_layer_token_embd.weight [128, 160003584] Q8_0",
                        "loaded_via": "--ple (alias --shard)",
                    },
                    "ngram_bf16_variant_bytes": 40960917696,
                    "per_expert_range_mib": [0.945, 1.289],
                    "per_layer_bytes_range_mib": [178, 330],
                    "graph_notes": "IQ3_XXS label is per-layer mixed (IQ1_M..IQ3_S/IQ3_XXS, blk.40 Q4_K); MTP off still loads blk.40 weights into RAM/VRAM.",
                }, sort_keys=True),
                "provenance": (
                    "reports/recon-rig-a.md §4 + reports/recon-rig-b.md §4 "
                    "(GGUF metadata/tensor parse read-only); task brief (11.699 GiB/41 "
                    "blocks, 11.277 GiB/40 layers, avg 1,182,515 B/expert, range "
                    "0.945-1.289 MiB)"
                ),
                "source_path": "reports/recon-rig-a.md",
                "notes": (
                    "IQ3_XXS reference build; expert quant is per-layer mixed, NOT "
                    "uniform IQ3_XXS. 41 blocks incl. blk.40 MTP (Q4_K); 40 main MoE "
                    "layers for bundling math. IQ quants deferred to V2."
                ),
            }
            q3 = {
                "name": MODEL_BASE_NAME,
                "quant": "Q3_K_XXS",
                "architecture": "qwen4exp",
                "layers": None, "block_count": None, "expert_count": None,
                "top_k": None, "shared_experts": None, "hidden": None,
                "intermediate": None, "embedding_length": None,
                "expert_feed_forward_length": None,
                "expert_bytes_avg": None, "expert_bytes_min": None,
                "expert_bytes_max": None, "total_expert_bytes": None,
                "main_shard_bytes": None, "ple_shard_bytes": None,
                "total_load_bytes": None,
                "provenance": "reports/recon-rig-b.md §4: Q3_K_XXS variant present; no metadata or measurements ingested",
                "source_path": "reports/recon-rig-b.md",
                "notes": "Q3_K_XXS variant present in one model directory (rig-b); not measured; no numbers recorded.",
            }
            for model in (q4ks, iq3, q3):
                _upsert(conn, "models", model, ["name", "quant"])
            counts["models"] = 3

            model_ids = {}
            for row in conn.execute("SELECT model_id, name, quant FROM models").fetchall():
                model_ids[(row["name"], row["quant"])] = row["model_id"]
            q4ks_id = model_ids[(MODEL_BASE_NAME, "Q4_K_S")]
            iq3_id = model_ids[(MODEL_BASE_NAME, "IQ3_XXS")]

            # ---------------- model shards ----------------
            # Paths are user-specific placeholders (<models_dir>/...); no concrete
            # machine layout or internal path is stored.
            shards = [
                (q4ks_id, 1, "main",
                 "<models_dir>/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf",
                 20924383520, None, None, 911, None, None,
                 "Q4_K_S main shard (911 tensors in shard 1; 20,924,383,520 B)",
                 "bench/template.json + task brief"),
                (q4ks_id, 2, "ple",
                 "<models_dir>/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                 21760487616, "GGUF", 3, 1, 3, None,
                 "shared ngram Q8_0 PLE shard (via --ple); bench/template.json model.ple",
                 "bench/template.json + reports/recon-rig-a.md"),
                (iq3_id, 1, "main",
                 "<models_dir>/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                 15537914144, "GGUF", 3, 911, 68, 11006752,
                 "GGUF v3 tensors=911 kv=68; split.tensors.count=912 total (1 in part 2); shard 1 15,537,914,144 B (14.47 GiB)",
                 "reports/recon-rig-a.md + reports/recon-rig-b.md"),
                (iq3_id, 2, "ple",
                 "<models_dir>/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                 21760487616, "GGUF", 3, 1, 3, None,
                 "PLE shard (named as IQ3_XXS-00002-of-00002.gguf beside the main shard on one sample box); tensor per_layer_token_embd.weight [128,160003584] Q8_0; loaded via --ple",
                 "reports/recon-rig-a.md + reports/recon-rig-b.md"),
                (iq3_id, 2, "ple-bf16-variant",
                 "<models_dir>/ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
                 40960917696, "GGUF", None, None, None, None,
                 "BF16 ngram variant, not the baseline (38.15 GiB)",
                 "reports/recon-rig-a.md"),
            ]
            for row in shards:
                data = {
                    "model_id": row[0], "shard_no": row[1], "role": row[2],
                    "path": row[3], "bytes": row[4], "gguf_magic": row[5],
                    "gguf_version": row[6], "tensor_count": row[7],
                    "kv_count": row[8], "data_offset": row[9],
                    "note": row[10], "source_path": row[11],
                }
                _upsert(conn, "model_shards", data, ["model_id", "path"])
            counts["model_shards"] = len(shards)

            # ---------------- recipes ----------------
            base_flags = "-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none"
            p1_flags = base_flags + " --parallel 1"
            commit = "333ab2e"
            commit_note = (
                "commit 333ab2e (full SHA 333ab2e26dcde7a169f85dade54aa1de3845265d "
                "per build notes); binary path stored as a placeholder"
            )
            recipes = [
                {
                    "name": "v1-locked-q4ks-llm2-t12",
                    "machine": "rig-a",
                    "model": f"{MODEL_BASE_NAME} [Q4_K_S]",
                    "model_id": q4ks_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 12, "parallel": 1, "context": 4096,
                    "source_path": "docs/knowledge.md",
                    "source_quote": "**Locked V1 baselines (Q4_K_S): llm2 41.4 @ -t12 · vps 33.5 @ -t12.**",
                    "notes": (
                        "Locked V1 baseline recipe for Rig A. Flags string per "
                        "task brief / AGENTS.md; knowledge.md line 27 documents the same "
                        "flags with `--parallel 1` appended (separate variant row). "
                        + commit_note
                    ),
                },
                {
                    "name": "v1-locked-q4ks-vps-t12",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [Q4_K_S]",
                    "model_id": q4ks_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 12, "parallel": 1, "context": 4096,
                    "source_path": "docs/knowledge.md",
                    "source_quote": "**Locked V1 baselines (Q4_K_S): llm2 41.4 @ -t12 · vps 33.5 @ -t12.**",
                    "notes": (
                        "Locked V1 baseline recipe for Rig B. Flags string per "
                        "task brief / AGENTS.md; knowledge.md line 27 documents the same "
                        "flags with `--parallel 1` appended (separate variant row). "
                        + commit_note
                    ),
                },
                {
                    "name": "v1-locked-q4ks-llm2-t12-p1flag",
                    "machine": "rig-a",
                    "model": f"{MODEL_BASE_NAME} [Q4_K_S]",
                    "model_id": q4ks_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": p1_flags,
                    "threads": 12, "parallel": 1, "context": 4096,
                    "source_path": "docs/knowledge.md",
                    "source_quote": "Flags: `-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none --parallel 1`.",
                    "notes": "knowledge.md line 27 flags variant with --parallel 1 appended in the flags string.",
                },
                {
                    "name": "v1-locked-q4ks-vps-t12-p1flag",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [Q4_K_S]",
                    "model_id": q4ks_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": p1_flags,
                    "threads": 12, "parallel": 1, "context": 4096,
                    "source_path": "docs/knowledge.md",
                    "source_quote": "Flags: `-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none --parallel 1`.",
                    "notes": "knowledge.md line 27 flags variant with --parallel 1 appended in the flags string.",
                },
                {
                    "name": "phase0-iq3-llm2-sweep",
                    "machine": "rig-a",
                    "model": f"{MODEL_BASE_NAME} [IQ3_XXS]",
                    "model_id": iq3_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": None, "parallel": 1, "context": 4096,
                    "source_path": "docs/knowledge.md",
                    "source_quote": "- **IQ3_XXS** (3.25 bpw, main shard 15.54 GB) — expert tensors IQ3_S/IQ2_*, expensive codebook dequant.",
                    "notes": "Phase-0 IQ3_XXS thread sweep on rig-a (-t1/-t6/-t12); threads vary per point.",
                },
                {
                    "name": "phase0-iq3-vps-sweep",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [IQ3_XXS]",
                    "model_id": iq3_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": None, "parallel": 1, "context": 4096,
                    "source_path": "docs/knowledge.md",
                    "source_quote": "- **IQ3_XXS** (3.25 bpw, main shard 15.54 GB) — expert tensors IQ3_S/IQ2_*, expensive codebook dequant.",
                    "notes": "Phase-0 IQ3_XXS thread sweep on rig-b (-t1/-t12/-t24); threads vary per point.",
                },
                {
                    "name": "phase0-baseline-iq3-llm2-t6",
                    "machine": "rig-a",
                    "model": f"{MODEL_BASE_NAME} [IQ3_XXS]",
                    "model_id": iq3_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 6, "parallel": 1, "context": 4096,
                    "source_path": "docs/orchestration.md",
                    "source_quote": "- [x] Baselines measured (D2): vps 37.77 tok/s; llm2 28.34 tok/s (both sm_75, -lm none, -ncmoe 22, no-ngram, MTP off).",
                    "notes": "D2 baseline run (x=28.34 tok/s); thread count not stated in D2 bullet, build plan specified -t 6 for rig-a.",
                },
                {
                    "name": "phase0-baseline-iq3-vps-t24",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [IQ3_XXS]",
                    "model_id": iq3_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 24, "parallel": 1, "context": 4096,
                    "source_path": "docs/orchestration.md",
                    "source_quote": "- [x] Baselines measured (D2): vps 37.77 tok/s; llm2 28.34 tok/s (both sm_75, -lm none, -ncmoe 22, no-ngram, MTP off).",
                    "notes": "D2 baseline run (x=37.77 tok/s); thread count not stated in D2 bullet, build plan specified -t 24 for rig-b.",
                },
                {
                    "name": "ab-q4ks-vps-t24",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [Q4_K_S]",
                    "model_id": q4ks_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 24, "parallel": 1, "context": 4096,
                    "source_path": "docs/orchestration.md",
                    "source_quote": "Q4_K_S @-t24 = 31.46 (-16.4% vs 37.61); @-t12 = 33.56. Same-session IQ3 control: 37.13@-t24, 38.72@-t12.",
                    "notes": "vps Q4_K_S A/B run: SLOWER on the BW-bound box.",
                },
                {
                    "name": "ab-q4ks-vps-t12",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [Q4_K_S]",
                    "model_id": q4ks_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 12, "parallel": 1, "context": 4096,
                    "source_path": "docs/orchestration.md",
                    "source_quote": "Q4_K_S @-t24 = 31.46 (-16.4% vs 37.61); @-t12 = 33.56. Same-session IQ3 control: 37.13@-t24, 38.72@-t12.",
                    "notes": "vps Q4_K_S A/B intermediate point.",
                },
                {
                    "name": "ab-iq3-vps-t24",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [IQ3_XXS]",
                    "model_id": iq3_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 24, "parallel": 1, "context": 4096,
                    "source_path": "docs/orchestration.md",
                    "source_quote": "Q4_K_S @-t24 = 31.46 (-16.4% vs 37.61); @-t12 = 33.56. Same-session IQ3 control: 37.13@-t24, 38.72@-t12.",
                    "notes": "Same-session IQ3_XXS control on vps at -t24.",
                },
                {
                    "name": "ab-iq3-vps-t12",
                    "machine": "rig-b",
                    "model": f"{MODEL_BASE_NAME} [IQ3_XXS]",
                    "model_id": iq3_id,
                    "llama_cpp_commit": commit,
                    "binary": "<llama_build>/bin/llama-server",
                    "flags": base_flags,
                    "threads": 12, "parallel": 1, "context": 4096,
                    "source_path": "docs/orchestration.md",
                    "source_quote": "Q4_K_S @-t24 = 31.46 (-16.4% vs 37.61); @-t12 = 33.56. Same-session IQ3 control: 37.13@-t24, 38.72@-t12.",
                    "notes": "Same-session IQ3_XXS control on vps at -t12.",
                },
            ]
            for recipe in recipes:
                recipe.setdefault("created_at", now)
                _upsert(conn, "recipes", recipe, ["name"])
            counts["recipes"] = len(recipes)
            recipe_ids = {
                r["name"]: r["recipe_id"]
                for r in conn.execute("SELECT recipe_id, name FROM recipes").fetchall()
            }

            # ---------------- facts ----------------
            # Curated facts are deterministic from the repo alone: quotes whose
            # source file is committed (AGENTS.md / README.md / docs/knowledge.md)
            # keep their source_path and are verified verbatim; quotes whose origin
            # doc is gitignored or absent are stored with the embedded quote and
            # source_path='(not in repo)' (doc name kept in note), no warning.
            fact_count = 0
            fact_missing = []
            for topic, machine, rel_path, quote, note in _seed_facts(repo_root):
                src = repo_root / rel_path
                if src.exists():
                    text = src.read_text()
                    if not _quote_ok(text, quote):
                        fact_missing.append((rel_path, quote[:80]))
                        continue
                    source_path = rel_path
                    final_note = note
                else:
                    source_path = "(not in repo)"
                    final_note = f"{note} [origin: {rel_path}]"
                fact_key = hashlib.sha256(
                    json.dumps([rel_path, topic, machine, quote], sort_keys=True).encode()
                ).hexdigest()[:32]
                data = {
                    "fact_key": fact_key,
                    "topic": topic,
                    "machine": machine,
                    "source_path": source_path,
                    "source_quote": quote,
                    "note": final_note,
                    "ingested_at": now,
                }
                _upsert(conn, "facts", data, ["fact_key"])
                fact_count += 1
            counts["facts"] = fact_count
            counts["facts_missing"] = len(fact_missing)
            if fact_missing:
                print(
                    "WARNING: curated fact quotes not found verbatim in present "
                    "source files (skipped): "
                    + "; ".join(f"{p}: {q!r}" for p, q in fact_missing),
                    file=sys.stderr,
                    flush=True,
                )

            # ---------------- baselines ----------------
            model_name = MODEL_BASE_NAME
            locked_llm2_recipe = recipe_ids.get("v1-locked-q4ks-llm2-t12")
            locked_vps_recipe = recipe_ids.get("v1-locked-q4ks-vps-t12")
            baseline_rows = []

            def b(machine, quant, threads, value, locked, label, source, quote,
                  note=None, recipe_id=None, metric="tg_tok_s", n=1,
                  unit="tok/s"):
                baseline_rows.append((
                    machine, model_name, quant, threads, n, metric, value, unit,
                    locked, label, source, quote, note, recipe_id,
                ))

            # knowledge.md locked + sweep table
            locked_quote_k = "**Locked V1 baselines (Q4_K_S): llm2 41.4 @ -t12 · vps 33.5 @ -t12.**"
            b("rig-a", "Q4_K_S", 12, 41.4, True, "locked_baseline",
              "docs/knowledge.md", locked_quote_k,
              "knowledge.md rounded locked baseline (41.4).", locked_llm2_recipe)
            b("rig-b", "Q4_K_S", 12, 33.5, True, "locked_baseline",
              "docs/knowledge.md", locked_quote_k,
              "knowledge.md rounded locked baseline (33.5).", locked_vps_recipe)
            for q, vals, quote in (
                ("IQ3_XXS", [(1, 7.8), (6, 28.4), (12, 29.7)],
                 "| llm2 | IQ3_XXS | 7.8 | 28.4 | 29.7 | — | — |"),
                ("Q4_K_S", [(1, 13.8), (6, 38.6), (12, 41.4)],
                 "| llm2 | Q4_K_S | 13.8 | 38.6 | **41.4** | — | — |"),
            ):
                for t, v in vals:
                    b("rig-a", q, t, v, False, "phase0_sweep_table",
                      "docs/knowledge.md", quote, "knowledge.md x (tok/s), median-of-3")
            for q, vals, quote in (
                ("IQ3_XXS", [(1, 7.6), (12, 36.3), (24, 37.6)],
                 "| vps | IQ3_XXS | 7.6 | — | 36.3 | — | 37.6 |"),
                ("Q4_K_S", [(1, 13.1), (6, 32.3), (12, 33.5), (16, 32.7), (24, 31.8)],
                 "| vps | Q4_K_S | 13.1 | 32.3 | **33.5** | 32.7 | 31.8 |"),
            ):
                for t, v in vals:
                    b("rig-b", q, t, v, False, "phase0_sweep_table",
                      "docs/knowledge.md", quote, "knowledge.md x (tok/s), median-of-3")

            # DRAM BW claims (every source variant preserved)
            b("rig-a", None, None, 39.0, False, "dram_bw_claim",
              "docs/knowledge.md", "DRAM read BW (measured): llm2 ~39 GB/s · vps ~19 GB/s.",
              "approximate value (~39 GB/s) as printed in knowledge.md",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")
            b("rig-b", None, None, 19.0, False, "dram_bw_claim",
              "docs/knowledge.md", "DRAM read BW (measured): llm2 ~39 GB/s · vps ~19 GB/s.",
              "approximate value (~19 GB/s) as printed in knowledge.md",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")
            b("rig-a", None, None, 39.24, False, "dram_bw_claim",
              "docs/orchestration.md",
              "Raw DRAM read BW: llm2 39.24 GB/s vs vps 19.34 GB/s (llm2 2.03x faster).",
              "orchestration.md investigation (clean, both rigs)",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")
            b("rig-b", None, None, 19.34, False, "dram_bw_claim",
              "docs/orchestration.md",
              "Raw DRAM read BW: llm2 39.24 GB/s vs vps 19.34 GB/s (llm2 2.03x faster).",
              "orchestration.md investigation (clean, both rigs)",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")
            agents_quote = (
                "- Locked baselines (Q4_K_S): Rig A 41.39 tok/s @ `-t 12`; "
                "Rig B 33.52 tok/s @ `-t 12`; DRAM BW Rig A 39.21 / Rig B 19.53 GB/s."
            )
            b("rig-a", None, None, 39.21, False, "dram_bw_claim", "AGENTS.md",
              agents_quote, "AGENTS.md Rig A (=rig-a) DRAM BW variant",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")
            b("rig-b", None, None, 19.53, False, "dram_bw_claim", "AGENTS.md",
              agents_quote, "AGENTS.md Rig B (=rig-b) DRAM BW variant",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")

            # D2 (IQ3_XXS) baselines with unknown thread count in source
            b("rig-a", "IQ3_XXS", None, 28.34, False, "phase0_baseline_d2",
              "docs/orchestration.md",
              "- [x] Baselines measured (D2): vps 37.77 tok/s; llm2 28.34 tok/s (both sm_75, -lm none, -ncmoe 22, no-ngram, MTP off).",
              "threads not stated in D2 bullet; build plan specified -t 6 for rig-a")
            b("rig-b", "IQ3_XXS", None, 37.77, False, "phase0_baseline_d2",
              "docs/orchestration.md",
              "- [x] Baselines measured (D2): vps 37.77 tok/s; llm2 28.34 tok/s (both sm_75, -lm none, -ncmoe 22, no-ngram, MTP off).",
              "threads not stated in D2 bullet; build plan specified -t 24 for rig-b")

            # Investigation x vs -t line
            inv_quote = (
                "- x vs -t: llm2 7.78(-t1)/28.42(-t6)/29.73(-t12); "
                "vps 7.63(-t1)/36.34(-t12)/37.61(-t24)."
            )
            for t, v in ((1, 7.78), (6, 28.42), (12, 29.73)):
                b("rig-a", "IQ3_XXS", t, v, False, "phase0_investigation_sweep",
                  "docs/orchestration.md", inv_quote,
                  "orchestration.md investigation clean sweep")
            for t, v in ((1, 7.63), (12, 36.34), (24, 37.61)):
                b("rig-b", "IQ3_XXS", t, v, False, "phase0_investigation_sweep",
                  "docs/orchestration.md", inv_quote,
                  "orchestration.md investigation clean sweep")

            # A/B experiment numbers
            ab_llm2_quote = (
                "x = 39.50 @-t6, 41.64 @-t12 -> **+39%/+40% vs IQ3_XXS (28.42/29.73)**. "
                "User's 'more weights -> BW-bound' intuition CONFIRMED (and bigger than the predicted 'wash')."
            )
            b("rig-a", "Q4_K_S", 6, 39.50, False, "ab_experiment",
              "docs/orchestration.md", ab_llm2_quote,
              "llm2 Q4_K_S A/B intermediate @-t6", locked_llm2_recipe)
            b("rig-a", "Q4_K_S", 12, 41.64, False, "ab_experiment",
              "docs/orchestration.md", ab_llm2_quote,
              "llm2 Q4_K_S A/B intermediate @-t12; line 56 calls this new baseline before clean resweep",
              locked_llm2_recipe)
            ab_vps_quote = (
                "Q4_K_S @-t24 = 31.46 (-16.4% vs 37.61); @-t12 = 33.56. "
                "Same-session IQ3 control: 37.13@-t24, 38.72@-t12."
            )
            b("rig-b", "Q4_K_S", 24, 31.46, False, "ab_experiment",
              "docs/orchestration.md", ab_vps_quote,
              "vps Q4_K_S A/B @-t24 (SLOWER)", recipe_ids.get("ab-q4ks-vps-t24"))
            b("rig-b", "Q4_K_S", 12, 33.56, False, "ab_experiment",
              "docs/orchestration.md", ab_vps_quote,
              "vps Q4_K_S A/B @-t12", recipe_ids.get("ab-q4ks-vps-t12"))
            b("rig-b", "IQ3_XXS", 24, 37.13, False, "ab_control",
              "docs/orchestration.md", ab_vps_quote,
              "same-session IQ3 control @-t24", recipe_ids.get("ab-iq3-vps-t24"))
            b("rig-b", "IQ3_XXS", 12, 38.72, False, "ab_control",
              "docs/orchestration.md", ab_vps_quote,
              "same-session IQ3 control @-t12", recipe_ids.get("ab-iq3-vps-t12"))

            # Clean re-sweep table (median-of-3) + locked rows
            vps_resweep_quote = (
                "- vps: -t1 13.12 / -t6 32.27 / -t12 33.52 (best) / -t16 32.65 / "
                "-t24 31.80. **LOCK: 33.52 @ -t12.**"
            )
            llm2_resweep_quote = (
                "- llm2: -t1 13.76 / -t6 38.59 / -t12 41.39 (best). "
                "**LOCK: 41.39 @ -t12.**"
            )
            for t, v in ((1, 13.12), (6, 32.27), (12, 33.52), (16, 32.65), (24, 31.80)):
                b("rig-b", "Q4_K_S", t, v, False, "phase0_clean_resweep",
                  "docs/orchestration.md", vps_resweep_quote,
                  "clean re-sweep median-of-3", locked_vps_recipe if t == 12 else None)
            for t, v in ((1, 13.76), (6, 38.59), (12, 41.39)):
                b("rig-a", "Q4_K_S", t, v, False, "phase0_clean_resweep",
                  "docs/orchestration.md", llm2_resweep_quote,
                  "clean re-sweep median-of-3", locked_llm2_recipe if t == 12 else None)
            b("rig-b", "Q4_K_S", 12, 33.52, True, "locked_baseline",
              "docs/orchestration.md", vps_resweep_quote,
              "LOCK: 33.52 @ -t12 (orchestration clean re-sweep)", locked_vps_recipe)
            b("rig-a", "Q4_K_S", 12, 41.39, True, "locked_baseline",
              "docs/orchestration.md", llm2_resweep_quote,
              "LOCK: 41.39 @ -t12 (orchestration clean re-sweep)", locked_llm2_recipe)

            # AGENTS locked baselines (Rig A/B aliases)
            b("rig-a", "Q4_K_S", 12, 41.39, True, "locked_baseline_agents",
              "AGENTS.md", agents_quote,
              "AGENTS.md Rig A 41.39 tok/s @ -t 12", locked_llm2_recipe)
            b("rig-b", "Q4_K_S", 12, 33.52, True, "locked_baseline_agents",
              "AGENTS.md", agents_quote,
              "AGENTS.md Rig B 33.52 tok/s @ -t 12", locked_vps_recipe)

            # Dispatch-brief dev DRAM BW variant (55.44) preserved alongside the
            # currently-ingested reports/microbench/result.json (67.56 at last read).
            b("dev", None, None, 55.437874756, False, "dram_bw_dispatch_brief",
              "task-dispatch-brief",
              "reports/microbench/result.json = DEV machine run (AMD EPYC, 8 logical cores, 55.44 GB/s)",
              "value reported in dispatch brief and in an earlier revision of "
              "reports/microbench/result.json read before concurrent overwrite; "
              "current file value is ingested by bench-result with its own provenance",
              metric="dram_read_bw_gbps", n=None, unit="GB/s")

            for (machine, model, quant, threads, n, metric, value, unit, locked,
                 label, source, quote, note, recipe_id) in baseline_rows:
                add_baseline(conn, machine, model, quant, threads, n, metric,
                             value, unit, locked, label, source, quote, note,
                             recipe_id)
            counts["baselines"] = len(baseline_rows)

            # ---------------- artifacts ----------------
            artifact_files = [
                ("AGENTS.md", "markdown"),
                ("README.md", "markdown"),
                ("docs/knowledge.md", "markdown"),
                ("docs/orchestration.md", "markdown"),
                ("reports/recon-rig-a.md", "markdown-report"),
                ("reports/recon-rig-b.md", "markdown-report"),
                ("reports/phase0-designs.md", "markdown-report"),
                ("reports/phase0-sim.md", "markdown-report"),
                ("reports/phase0-microbench.md", "markdown-report"),
                ("prehoc/constants.py", "python-source"),
                ("bench/microbench.py", "python-source"),
                ("bench/template.json", "json-data"),
            ]
            artifact_count = 0
            for rel, kind in artifact_files:
                if artifact_upsert(conn, repo_root / rel, kind):
                    artifact_count += 1
            counts["artifacts"] = artifact_count
    finally:
        conn.close()
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="Stdlib-only ingestion CLI for measurements/measurements.db "
                    "(schema in measurements/schema.sql)."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB),
                        help="SQLite DB path (default: measurements/measurements.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="create the DB from schema.sql")
    p_init.add_argument("--schema", default=str(SCHEMA_PATH),
                        help="schema SQL path (default: measurements/schema.sql)")
    p_init.add_argument("--db", default=argparse.SUPPRESS,
                        help="SQLite DB path (same as global --db)")

    p_br = sub.add_parser(
        "bench-result",
        help="ingest a bench/microbench.py result.json for a role",
    )
    p_br.add_argument("result_json", help="path to result.json")
    p_br.add_argument("--db", default=argparse.SUPPRESS,
                      help="SQLite DB path (same as global --db)")
    p_br.add_argument("--role", required=True, choices=sorted(ROLES),
                      help="rig-a | rig-b | dev (dev = non-rig verification machine)")

    p_prehoc = sub.add_parser(
        "prehoc",
        help="ingest prehoc/designs.json + prehoc/sim_results.json",
    )
    p_prehoc.add_argument("--db", default=argparse.SUPPRESS,
                          help="SQLite DB path (same as global --db)")
    p_prehoc.add_argument("--designs", default=str(REPO_ROOT / "prehoc" / "designs.json"),
                          help="designs.json path")
    p_prehoc.add_argument("--sim", default=str(REPO_ROOT / "prehoc" / "sim_results.json"),
                          help="sim_results.json path")
    p_prehoc.add_argument("--designs-source", default=None,
                          help="optional source_path label stored in rows/artifacts "
                               "(default: repo-relative path of --designs)")
    p_prehoc.add_argument("--sim-source", default=None,
                          help="optional source_path label for sim results")
    p_prehoc.add_argument("--source-note", default=None,
                          help="optional provenance note appended to artifact notes")

    p_seed = sub.add_parser(
        "seed",
        help="seed curated machines/models/recipes/baselines/facts from repo files",
    )
    p_seed.add_argument("--db", default=argparse.SUPPRESS,
                        help="SQLite DB path (same as global --db)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = Path(args.db)
    try:
        if args.command == "init":
            init_db(db_path, Path(args.schema))
            print(f"init: created/verified {db_path} from {args.schema}")
        elif args.command == "bench-result":
            info = ingest_bench_result(db_path, args.result_json, args.role)
            print(
                "bench-result: machine={machine} role={role} status={status} "
                "run_key={run_key} sweep_rows={sweep_rows} concurrent_rows={concurrent_rows}"
                .format(**info)
            )
        elif args.command == "prehoc":
            info = ingest_prehoc(
                db_path, args.designs, args.sim,
                designs_source=args.designs_source,
                sim_source=args.sim_source,
                source_note=args.source_note,
            )
            print(
                "prehoc: designs={designs} sim_cells={sim_cells} sim_summary={sim_summary}"
                .format(**info)
            )
        elif args.command == "seed":
            counts = seed(db_path)
            print("seed: " + " ".join(f"{k}={v}" for k, v in counts.items()))
    except (sqlite3.Error, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
