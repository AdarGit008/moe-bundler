#!/usr/bin/env python3
"""measurements/test_ingest.py — stdlib unittest for measurements/ingest.py.

Builds a temporary SQLite DB from measurements/schema.sql, ingests a synthetic
mini bench/microbench.py result.json (steps A/B/C/D) for a role, and asserts
round-trip queries across every table the harness feeds. Also covers the
check_only (steps A+B only) path, re-ingest idempotency, and prehoc ingestion.

Run:  python3 -m unittest measurements/test_ingest.py -v
   or python3 measurements/test_ingest.py
"""

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ingest  # noqa: E402


REQUIRED_TABLES = {
    "machines", "models", "model_shards", "recipes", "runs",
    "arch_measurements", "bw_summary", "bw_samples", "thread_sweep",
    "concurrent_runs", "concurrent_per_request", "baselines",
    "bundle_designs", "sim_meta", "sim_designs", "sim_cells",
    "sim_rows_per_expert", "sim_worst_case", "sim_summary",
    "facts", "artifacts",
}


def synthetic_result(check_only=False):
    """A synthetic result.json shaped exactly like run_benchmarks() output."""
    result = {
        "template": "/tmp/synthetic-template.json",
        "timestamp_utc": "2027-01-01T00:00:00Z",
        "check_only": check_only,
        "model": {
            "path": "<models_dir>/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf",
            "ple": "<models_dir>/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
            "expert_count": 256,
            "top_k": 8,
            "blocks": 40,
        },
        "server": {
            "binary": "<llama_build>/llama-333ab2e/bin/llama-server",
            "flags": "-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none --host 127.0.0.1 --port 8080",
            "host": "127.0.0.1",
            "port": 8080,
        },
        "bench": {
            "threads": [1, 2, 4, 6],
            "concurrent": [1, 2, 4],
            "n_predict": 128,
            "repeats": 3,
            "load_guard": True,
            "out_dir": "reports/microbench",
            "prompt_chars": 441,
        },
        "arch": {
            "model_name": "Intel(R) Core(TM) i7-3930K CPU @ 3.20GHz",
            "logical_cores": 12,
            "flags_observed": ["avx", "sse2", "ssse3"],
            "avx": True,
            "avx2": False,
            "f16c": False,
            "fma": False,
        },
        "bw": {
            "gbps": 39.25,
            "bytes_per_second": 39250000000.0,
            "peak_threads": 8,
            "threads": [
                {"threads": 1, "gbps": 10.0, "bytes_per_second": 10000000000.0},
                {"threads": 8, "gbps": 39.25, "bytes_per_second": 39250000000.0},
            ],
            "method": "synthetic cc -O2 -pthread probe",
            "buffer_bytes": 1073741824,
            "reps": 3,
        },
    }
    if check_only:
        return result

    result["sweep"] = {
        "rows": [
            {
                "threads": t,
                "pp_median": 100.0 + t,
                "tg_median": tg,
                "wall_median_s": 5.0 + t,
                "pp_samples": [100.0 + t, 101.0 + t, 99.0 + t],
                "tg_samples": [tg, tg + 0.1, tg - 0.1],
                "prompt_tokens": 300,
                "repeats": 3,
                "server_ready_s": 12.5,
            }
            for t, tg in ((1, 7.8), (2, 15.0), (4, 41.0), (6, 41.2))
        ],
        "memory_bound": {
            "threads": 4,
            "next_threads": 6,
            "tg_delta_fraction": 0.004878,
            "threshold": 0.02,
        },
        "concurrent_threads": 4,
    }
    result["concurrent"] = {
        "threads": 4,
        "rows": [
            {
                "n": n,
                "aggregate_pp_median": pp,
                "aggregate_tg_median": tg,
                "wall_median_s": wall,
                "pp_samples": [pp, pp + 1.0, pp - 1.0],
                "tg_samples": [tg, tg + 0.5, tg - 0.5],
                "per_request": [
                    {
                        "index": i,
                        "wall_seconds": wall,
                        "prompt_per_second": pp / n,
                        "predicted_per_second": tg / n,
                        "prompt_tokens": 300,
                        "predicted_tokens": 128,
                    }
                    for i in range(n)
                ],
                "prompt_tokens": 300,
                "repeats": 3,
                "server_ready_s": 12.5,
            }
            for n, pp, tg, wall in (
                (1, 180.0, 41.0, 3.2),
                (2, 320.0, 44.0, 5.8),
                (4, 350.0, 45.0, 12.0),
            )
        ],
        "scaling": {
            "baseline_n": 1,
            "baseline_pp": 180.0,
            "baseline_tg": 41.0,
            "factors": [
                {"n": 2, "pp_vs_n1": 320.0 / 180.0,
                 "tg_vs_n1": 44.0 / 41.0, "ideal": 2.0},
                {"n": 4, "pp_vs_n1": 350.0 / 180.0,
                 "tg_vs_n1": 45.0 / 41.0, "ideal": 4.0},
            ],
        },
    }
    return result


def synthetic_prehoc():
    designs = [
        {
            "id": "cyclic_K64_B4_m8",
            "construction": "cyclic", "K": 64, "B": 4, "m": 8, "v": 256,
            "layers": 40, "replication_r": 1.0, "shortlisted": True,
            "pareto_frontier": True,
            "coverage": {
                "expert_coverage_fraction": 1.0, "covered_experts": 256,
                "uncovered_experts_per_layer": 0, "layer_fully_covered": True,
                "pair_coverage_fraction": 0.2471, "triple_coverage_fraction": 0.06031,
                "per_layer_expert_coverage": {
                    "cells": 10240, "cells_ge1": 10240,
                    "cells_ge1_fraction": 1.0, "count_min": 1,
                    "count_mean": 1.0, "count_max": 1,
                },
            },
            "multiplicity": {"min": 1, "mean": 1.0, "max": 1, "std": 0.0},
            "balance": {
                "max_over_mean": 1.0, "multiplicity_std": 0.0,
                "pair_max_over_mean_all": 1.0, "pair_max_over_mean_covered": 1.0,
            },
            "lambda2": {
                "total_incidences": 1, "min_all": 0, "mean_all": 0.1,
                "max_all": 1, "min_covered": 1, "mean_covered": 1.0,
                "max_covered": 1, "covered_pairs": 10, "covered_fraction": 0.2471,
                "universe_pairs": 32640,
            },
            "lambda3": {
                "total_incidences": 1, "min_all": 0, "mean_all": 0.01,
                "max_all": 1, "min_covered": 1, "mean_covered": 1.0,
                "max_covered": 1, "covered_triples": 10, "covered_fraction": 0.06031,
                "universe_triples": 2763520,
            },
            "distinctness": {
                "blocks_distinct": True, "bundles_distinct": True, "distinct_blocks": 4,
            },
            "ram": {
                "duplication_factor": 1.0, "ram_duplication_factor": 1.0,
                "total_resident_expert_copies": 10240, "layer_resident_bytes": 423624704,
                "total_resident_bytes": 16944988160, "base_expert_copies": 10240,
                "base_expert_bytes": 16944988160, "expert_bytes": 1654784,
                "expert_bytes_is_estimate": False,
            },
            "packaging": {
                "layer_span_m": 8, "layer_groups": 5, "group_sizes": [8, 8, 8, 8, 8],
                "physical_bundles": 20, "min_layers_per_bundle": 8,
                "max_layers_per_bundle": 8, "experts_per_bundle_avg": 512.0,
                "expert_copies_per_bundle_min": 512, "expert_copies_per_bundle_max": 512,
                "bytes_per_bundle_avg": 847249408.0,
                "bundle_granularity_bytes": 847249408,
                "total_resident_bytes_check": 16944988160.0,
            },
        }
    ]
    cell_stats = {
        "trials": 500,
        "bundles_touched": {"mean": 3.6, "max": 4, "min": 2, "median": 4.0, "p95": 4.0, "std": 0.5},
        "scattered_experts": {"mean": 8.0, "max": 8, "min": 8, "median": 8.0, "p95": 8.0, "std": 0.0},
        "units_touched": {"mean": 3.6, "max": 4, "min": 2, "median": 4.0, "p95": 4.0, "std": 0.5},
        "rounds": {"mean": 3.6, "max": 4, "min": 2, "median": 4.0, "p95": 4.0, "std": 0.5},
        "working_set_bytes": {"mean": 281000000.0, "max": 308000000, "min": 160000000, "median": 300000000.0, "p95": 308000000, "std": 1.0},
        "useful_bytes": {"mean": 21000000.0, "max": 21000000, "min": 21000000, "median": 21000000.0, "p95": 21000000, "std": 0.0},
        "padding_bytes": {"mean": 260000000.0, "max": 290000000, "min": 140000000, "median": 270000000.0, "p95": 290000000, "std": 1.0},
        "working_set_vs_flat": {"mean": 13.18, "max": 32.0, "min": 2.0, "median": 12.0, "p95": 30.0, "std": 1.0},
        "hot_bundle_row_fraction": {"mean": 0.348, "max": 0.5, "min": 0.2, "median": 0.35, "p95": 0.45, "std": 0.1},
        "uncovered_experts": {"mean": 0.0, "max": 0, "min": 0, "median": 0.0, "p95": 0.0, "std": 0.0},
        "uncovered_rows": {"mean": 0.0, "max": 0, "min": 0, "median": 0.0, "p95": 0.0, "std": 0.0},
        "expert_rows_computed": {"mean": 8.0, "max": 8, "min": 8, "median": 8.0, "p95": 8.0, "std": 0.0},
        "rows_per_touched_unit": {"mean": 2.2, "max": 4, "min": 1, "median": 2.0, "p95": 4.0, "std": 0.5},
    }
    sim = {
        "meta": {
            "trials": 500, "seed": 20261230, "expert_bytes": 1654784,
            "expert_bytes_is_estimate": False, "ns": [1],
            "priors": ["uniform"], "policies": ["flat", "greedy_count"],
            "note": "synthetic unit-test fixture",
        },
        "designs": [
            {
                "design": {
                    "construction": "cyclic", "K": 64, "B": 4, "m": 8,
                    "replication_r": 1.0, "full_coverage": True,
                    "expert_bytes": 1654784,
                    "design_id": "cyclic_K64_B4_m8_r1.0",
                },
                "trials": 500, "seed": 20261230, "ns": [1],
                "priors": ["uniform"], "policies": ["flat", "greedy_count"],
                "by_prior_n_policy": {
                    "uniform|n=1|flat": cell_stats,
                    "uniform|n=1|greedy_count": cell_stats,
                },
                "rows_per_expert": {
                    "uniform|n=1": {
                        "trials": 500,
                        "mean_distinct_experts": 8.0,
                        "min_distinct_experts": 8,
                        "max_distinct_experts": 8,
                        "mean_rows_per_expert": 1.0,
                        "max_rows_per_expert": 1,
                        "mean_fraction_experts_with_1_row": 1.0,
                        "mean_fraction_rows_on_1row_experts": 1.0,
                        "histogram_fraction": {"1": 1.0},
                        "theoretical_max_distinct_experts": 8,
                        "theoretical_max_rows_per_expert": 8,
                    }
                },
                "theoretical_worst_case": {
                    "1": {
                        "flat_working_set_bytes_max": 13238272,
                        "bundle_bundles_touched_max": 4,
                        "bundle_rounds_max": 4,
                        "bundle_working_set_bytes_max": 423624704,
                        "full_coverage_design": True,
                    }
                },
            }
        ],
    }
    return designs, sim


class IngestTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.db = self.tmp / "measurements.db"
        ingest.init_db(self.db)

    def tearDown(self):
        self.tmpdir.cleanup()

    def q(self, sql, params=()):
        conn = sqlite3.connect(str(self.db))
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def count(self, table):
        return self.q(f"SELECT COUNT(*) AS c FROM {table}")[0]["c"]

    # -- schema / init -----------------------------------------------------
    def test_init_creates_all_tables(self):
        names = {
            r["name"]
            for r in self.q("SELECT name FROM sqlite_master WHERE type='table'")
        }
        self.assertTrue(REQUIRED_TABLES.issubset(names),
                        f"missing tables: {REQUIRED_TABLES - names}")
        artifacts = self.q("SELECT path, kind, sha256 FROM artifacts")
        self.assertTrue(any(a["kind"] == "schema" and a["sha256"] for a in artifacts))

    def test_cli_init(self):
        db2 = self.tmp / "cli.db"
        rc = ingest.main(["--db", str(db2), "init"])
        self.assertEqual(rc, 0)
        self.assertTrue(db2.exists())

    # -- full bench result -------------------------------------------------
    def test_bench_result_full_round_trip(self):
        result_path = self.tmp / "result.json"
        result_path.write_text(json.dumps(synthetic_result(False)))
        info = ingest.ingest_bench_result(self.db, result_path, "rig-a")
        self.assertEqual(info["role"], "rig-a")
        self.assertEqual(info["machine"], "rig-a")
        self.assertEqual(info["status"], "complete")
        self.assertEqual(info["sweep_rows"], 4)
        self.assertEqual(info["concurrent_rows"], 3)

        runs = self.q("SELECT * FROM runs")
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run["status"], "complete")
        self.assertEqual(run["role"], "rig-a")
        self.assertEqual(run["machine"], "rig-a")
        self.assertEqual(run["harness"], "bench/microbench.py")
        self.assertEqual(run["template_path"], "/tmp/synthetic-template.json")
        self.assertEqual(run["timestamp_utc"], "2027-01-01T00:00:00Z")
        self.assertEqual(run["check_only"], 0)
        self.assertEqual(run["sweep_concurrent_threads"], 4)
        self.assertEqual(run["sweep_memory_bound_threads"], 4)
        self.assertEqual(run["sweep_next_threads"], 6)
        self.assertAlmostEqual(run["sweep_tg_delta_fraction"], 0.004878)
        self.assertIsNotNone(run["model_id"])
        self.assertIsNotNone(run["recipe_id"])

        # machine was auto-created for the role with arch fields
        m = self.q("SELECT * FROM machines WHERE host_alias='rig-a'")[0]
        self.assertEqual(m["role_alias"], "rig-a")
        self.assertEqual(m["logical_cores"], 12)
        self.assertEqual(m["avx"], 1)
        self.assertEqual(m["avx2"], 0)
        self.assertEqual(m["f16c"], 0)
        self.assertEqual(m["fma"], 0)
        self.assertIn("i7-3930K", m["cpu_model"])

        # arch
        arch = self.q("SELECT * FROM arch_measurements")
        self.assertEqual(len(arch), 1)
        self.assertEqual(arch[0]["run_id"], run["run_id"])
        self.assertEqual(arch[0]["model_name"], "Intel(R) Core(TM) i7-3930K CPU @ 3.20GHz")
        self.assertEqual(arch[0]["logical_cores"], 12)
        self.assertIn("avx", json.loads(arch[0]["flags_observed_json"]))

        # bw summary + samples
        bw = self.q("SELECT * FROM bw_summary")
        self.assertEqual(len(bw), 1)
        self.assertEqual(bw[0]["run_id"], run["run_id"])
        self.assertAlmostEqual(bw[0]["gbps"], 39.25)
        self.assertEqual(bw[0]["peak_threads"], 8)
        samples = self.q("SELECT * FROM bw_samples ORDER BY threads")
        self.assertEqual([s["threads"] for s in samples], [1, 8])
        self.assertAlmostEqual(samples[-1]["gbps"], 39.25)

        # thread sweep
        sweep = self.q("SELECT * FROM thread_sweep ORDER BY threads")
        self.assertEqual([s["threads"] for s in sweep], [1, 2, 4, 6])
        self.assertAlmostEqual(sweep[2]["tg_median"], 41.0)
        self.assertAlmostEqual(sweep[2]["pp_median"], 104.0)
        tg_samples = json.loads(sweep[0]["tg_samples_json"])
        self.assertEqual(len(tg_samples), 3)
        self.assertAlmostEqual(tg_samples[0], 7.8)
        self.assertAlmostEqual(tg_samples[1], 7.9)
        self.assertEqual(sweep[0]["repeats"], 3)
        self.assertEqual(sweep[0]["prompt_tokens"], 300)

        # concurrent + per-request
        conc = self.q("SELECT * FROM concurrent_runs ORDER BY n")
        self.assertEqual([c["n"] for c in conc], [1, 2, 4])
        self.assertAlmostEqual(conc[1]["aggregate_tg_median"], 44.0)
        self.assertAlmostEqual(conc[1]["tg_vs_n1"], 44.0 / 41.0)
        self.assertEqual(conc[1]["scaling_baseline_n"], 1)
        self.assertEqual(conc[1]["ideal_scaling"], 2.0)
        per_req = self.q("SELECT * FROM concurrent_per_request ORDER BY n, request_index")
        self.assertEqual(len(per_req), 1 + 2 + 4)
        self.assertEqual([r["request_index"] for r in per_req if r["n"] == 4], [0, 1, 2, 3])
        self.assertAlmostEqual(per_req[0]["predicted_per_second"], 41.0)

        # measured baselines: 1 bw + 4 sweep + 3 concurrent tg + 3 concurrent pp
        self.assertEqual(self.count("baselines"), 11)
        bw_rows = self.q(
            "SELECT * FROM baselines WHERE metric='dram_read_bw_gbps'"
        )
        self.assertEqual(len(bw_rows), 1)
        self.assertAlmostEqual(bw_rows[0]["value"], 39.25)
        self.assertEqual(bw_rows[0]["unit"], "GB/s")
        tg_rows = self.q(
            "SELECT * FROM baselines WHERE metric='tg_tok_s' AND label='bench_result_thread_sweep' ORDER BY threads"
        )
        self.assertEqual([r["threads"] for r in tg_rows], [1, 2, 4, 6])
        self.assertAlmostEqual(tg_rows[2]["value"], 41.0)
        agg_rows = self.q(
            "SELECT * FROM baselines WHERE metric='aggregate_tg_tok_s' ORDER BY n"
        )
        self.assertEqual([r["n"] for r in agg_rows], [1, 2, 4])
        self.assertAlmostEqual(agg_rows[2]["value"], 45.0)
        self.assertEqual(agg_rows[2]["threads"], 4)

        # model auto-created with quant inferred from shard filename; shards recorded
        models = self.q("SELECT * FROM models")
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["quant"], "Q4_K_S")
        self.assertEqual(models[0]["expert_count"], 256)
        self.assertEqual(models[0]["layers"], 40)
        shards = self.q("SELECT * FROM model_shards ORDER BY shard_no")
        self.assertEqual(len(shards), 2)
        self.assertTrue(shards[0]["path"].endswith("Q4_K_S-00001-of-00002.gguf"))
        self.assertTrue(shards[1]["path"].endswith("ngram-Q8_0.gguf"))

        # recipe parsed from server/bench
        recipe = self.q("SELECT * FROM recipes")[0]
        self.assertEqual(recipe["machine"], "rig-a")
        self.assertEqual(recipe["llama_cpp_commit"], "333ab2e")
        self.assertEqual(recipe["context"], 4096)
        self.assertIsNone(recipe["parallel"])
        self.assertEqual(recipe["threads"], 4)
        self.assertIn("-ncmoe 22", recipe["flags"])

        # artifact recorded with sha256
        arts = self.q("SELECT * FROM artifacts WHERE kind='json-data'")
        self.assertTrue(any(a["path"] == str(result_path) or
                            a["path"].endswith("result.json") for a in arts))
        self.assertTrue(all(a["sha256"] for a in arts))

        # re-ingest same file: idempotent across every table
        counts_before = {
            t: self.count(t) for t in (
                "runs", "arch_measurements", "bw_summary", "bw_samples",
                "thread_sweep", "concurrent_runs", "concurrent_per_request",
                "baselines", "machines", "models", "model_shards", "recipes",
            )
        }
        ingest.ingest_bench_result(self.db, result_path, "rig-a")
        counts_after = {t: self.count(t) for t in counts_before}
        self.assertEqual(counts_before, counts_after)
        self.assertEqual(self.count("runs"), 1)

    # -- check_only result -------------------------------------------------
    def test_bench_result_check_only_dev(self):
        result_path = self.tmp / "dev-result.json"
        result_path.write_text(json.dumps(synthetic_result(True)))
        info = ingest.ingest_bench_result(self.db, result_path, "dev")
        self.assertEqual(info["machine"], "dev")
        self.assertEqual(info["status"], "check_only")
        self.assertEqual(self.count("runs"), 1)
        run = self.q("SELECT * FROM runs")[0]
        self.assertEqual(run["role"], "dev")
        self.assertEqual(run["status"], "check_only")
        self.assertEqual(run["check_only"], 1)
        self.assertEqual(self.count("bw_summary"), 1)
        self.assertEqual(self.count("bw_samples"), 2)
        self.assertEqual(self.count("thread_sweep"), 0)
        self.assertEqual(self.count("concurrent_runs"), 0)
        self.assertEqual(self.count("concurrent_per_request"), 0)
        self.assertEqual(self.count("baselines"), 1)
        machine = self.q("SELECT * FROM machines WHERE host_alias='dev'")[0]
        self.assertIn("not a rig", machine["notes"])
        self.assertEqual(machine["role_alias"], "dev")

    # -- prehoc ------------------------------------------------------------
    def test_prehoc_round_trip_and_replace(self):
        designs, sim = synthetic_prehoc()
        designs_path = self.tmp / "designs.json"
        sim_path = self.tmp / "sim_results.json"
        designs_path.write_text(json.dumps(designs))
        sim_path.write_text(json.dumps(sim))
        info = ingest.ingest_prehoc(self.db, designs_path, sim_path)
        self.assertEqual(info["designs"], 1)
        self.assertEqual(info["sim_cells"], 2)
        self.assertEqual(info["sim_summary"], 2)
        d = self.q("SELECT * FROM bundle_designs")[0]
        self.assertEqual(d["design_id"], "cyclic_K64_B4_m8")
        self.assertEqual(d["k"], 64)
        self.assertEqual(d["b"], 4)
        self.assertEqual(d["m"], 8)
        self.assertEqual(d["expert_bytes"], 1654784)
        self.assertEqual(d["expert_bytes_is_estimate"], 0)
        self.assertAlmostEqual(d["total_resident_bytes"], 16944988160)
        self.assertEqual(json.loads(d["group_sizes_json"]), [8, 8, 8, 8, 8])
        cells = self.q("SELECT * FROM sim_cells ORDER BY policy")
        self.assertEqual(len(cells), 2)
        self.assertAlmostEqual(cells[0]["bundles_touched_mean"], 3.6)
        summary = self.q("SELECT * FROM sim_summary WHERE policy='greedy_count'")[0]
        self.assertEqual(summary["cell_count"], 1)
        self.assertAlmostEqual(summary["wset_vs_flat_max"], 32.0)
        self.assertEqual(self.count("sim_meta"), 8)
        self.assertEqual(self.count("sim_designs"), 1)
        self.assertEqual(self.count("sim_rows_per_expert"), 1)
        self.assertEqual(self.count("sim_worst_case"), 1)
        worst = self.q("SELECT * FROM sim_worst_case")[0]
        self.assertEqual(worst["bundle_rounds_max"], 4)
        rowpe = self.q("SELECT * FROM sim_rows_per_expert")[0]
        self.assertEqual(rowpe["mean_distinct_experts"], 8.0)
        # re-ingest replaces, does not duplicate
        ingest.ingest_prehoc(self.db, designs_path, sim_path)
        self.assertEqual(self.count("bundle_designs"), 1)
        self.assertEqual(self.count("sim_cells"), 2)
        self.assertEqual(self.count("sim_summary"), 2)
        self.assertEqual(self.count("sim_designs"), 1)

    # -- prehoc design_id normalization / FK join --------------------------
    def test_prehoc_sim_rows_join_bundle_designs(self):
        designs, sim = synthetic_prehoc()
        designs_path = self.tmp / "designs.json"
        sim_path = self.tmp / "sim_results.json"
        designs_path.write_text(json.dumps(designs))
        sim_path.write_text(json.dumps(sim))
        ingest.ingest_prehoc(self.db, designs_path, sim_path)
        # sim_results.json carries "cyclic_K64_B4_m8_r1.0"; it must normalize
        # to the bundle_designs key "cyclic_K64_B4_m8".
        self.assertEqual(
            self.q("SELECT design_id FROM sim_designs")[0]["design_id"],
            "cyclic_K64_B4_m8",
        )
        orphans = self.q(
            "SELECT COUNT(*) AS c FROM sim_cells s "
            "LEFT JOIN bundle_designs b ON b.design_id = s.design_id "
            "WHERE b.design_id IS NULL"
        )[0]["c"]
        self.assertEqual(orphans, 0)
        for table in ("sim_designs", "sim_cells", "sim_rows_per_expert",
                      "sim_worst_case", "sim_summary"):
            bad = self.q(
                f"SELECT COUNT(*) AS c FROM {table} s "
                "LEFT JOIN bundle_designs b ON b.design_id = s.design_id "
                "WHERE b.design_id IS NULL"
            )[0]["c"]
            self.assertEqual(bad, 0, f"orphan rows in {table}")

    # -- bench-result baseline idempotency when numbers change -------------
    def test_bench_result_reingest_changed_numbers_replaces_baselines(self):
        result_path = self.tmp / "result.json"
        result = synthetic_result(False)
        result["bw"]["gbps"] = 39.25
        result_path.write_text(json.dumps(result))
        ingest.ingest_bench_result(self.db, result_path, "rig-a")
        before = self.count("baselines")
        self.assertEqual(
            self.q("SELECT value FROM baselines "
                   "WHERE metric='dram_read_bw_gbps'")[0]["value"],
            39.25,
        )
        # Mutate the result file and re-ingest: baselines must stay constant
        # (old bench_result_* rows for this source_path are replaced).
        result["bw"]["gbps"] = 40.0
        result["bw"]["bytes_per_second"] = 40000000000.0
        result_path.write_text(json.dumps(result))
        ingest.ingest_bench_result(self.db, result_path, "rig-a")
        self.assertEqual(self.count("baselines"), before)
        bw_rows = self.q(
            "SELECT value FROM baselines WHERE metric='dram_read_bw_gbps'"
        )
        self.assertEqual(len(bw_rows), 1)
        self.assertAlmostEqual(bw_rows[0]["value"], 40.0)

    # -- path sanitization (no account/home leakage) -----------------------
    def test_bench_result_sanitizes_home_paths(self):
        result = synthetic_result(True)
        result["template"] = "/home/alice/proj/bench/template.json"
        result["model"]["path"] = "/home/alice/models/m-Q4_K_S-00001-of-00002.gguf"
        result["model"]["ple"] = "/home/alice/models/ngram-Q8_0.gguf"
        result["server"]["binary"] = "/home/alice/llama-333ab2e/bin/llama-server"
        result["bench"]["out_dir"] = "/home/alice/out"
        result_path = self.tmp / "home-result.json"
        result_path.write_text(json.dumps(result))
        ingest.ingest_bench_result(self.db, result_path, "dev")
        run = self.q("SELECT * FROM runs")[0]
        self.assertEqual(run["template_path"], "~/proj/bench/template.json")
        self.assertEqual(run["model_path"], "~/models/m-Q4_K_S-00001-of-00002.gguf")
        self.assertEqual(run["ple_path"], "~/models/ngram-Q8_0.gguf")
        self.assertEqual(run["server_binary"], "~/llama-333ab2e/bin/llama-server")
        self.assertEqual(run["out_dir"], "~/out")
        shard = self.q("SELECT path FROM model_shards WHERE role='main'")[0]
        self.assertEqual(shard["path"], "~/models/m-Q4_K_S-00001-of-00002.gguf")
        recipe = self.q("SELECT binary FROM recipes")[0]
        self.assertEqual(recipe["binary"], "~/llama-333ab2e/bin/llama-server")
        self._assert_no_leaks()

    # -- seed determinism / no gitignored dependencies ---------------------
    def _assert_no_leaks(self):
        needles = ("alice", "/home/")
        tables = [
            r["name"] for r in self.q(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        ]
        for table in tables:
            cur = sqlite3.connect(str(self.db)).execute(f"SELECT * FROM {table}")
            cols = [d[0] for d in cur.description]
            for row in cur:
                for col, val in zip(cols, row):
                    if isinstance(val, str):
                        for needle in needles:
                            self.assertNotIn(
                                needle, val,
                                f"leak {needle!r} in {table}.{col}",
                            )

    def _fresh_clone_repo(self):
        """Minimal repo containing only committed docs (no gitignored files)."""
        root = self.tmp / "fresh-clone"
        (root / "docs").mkdir(parents=True)
        for rel in ("AGENTS.md", "README.md", "docs/knowledge.md"):
            (root / rel).write_text((ingest.REPO_ROOT / rel).read_text())
        return root

    def test_seed_fresh_clone_zero_warnings(self):
        root = self._fresh_clone_repo()
        err = io.StringIO()
        with redirect_stderr(err):
            counts = ingest.seed(self.db, root)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(counts["facts"], 72)
        self.assertEqual(counts["facts_missing"], 0)
        self.assertEqual(self.count("facts"), 72)
        self.assertEqual(counts["machines"], 2)
        self.assertEqual(counts["models"], 3)
        self.assertEqual(counts["recipes"], len(
            self.q("SELECT name FROM recipes")
        ))
        # Committed quotes keep their source_path; gitignored/absent origins
        # fall back to '(not in repo)' with the doc name in note.
        committed = self.q(
            "SELECT COUNT(*) AS c FROM facts "
            "WHERE source_path IN ('AGENTS.md','README.md','docs/knowledge.md')"
        )[0]["c"]
        self.assertEqual(committed, 25)
        fallback = self.q(
            "SELECT note FROM facts WHERE source_path='(not in repo)'"
        )
        self.assertEqual(len(fallback), 47)
        self.assertTrue(all("[origin: " in r["note"] for r in fallback))
        self._assert_no_leaks()

    def test_seed_idempotent_double_run(self):
        root = self._fresh_clone_repo()
        ingest.seed(self.db, root)
        tables = ("machines", "models", "model_shards", "recipes", "baselines",
                  "facts", "artifacts", "bundle_designs")
        first = {t: self.count(t) for t in tables}
        ingest.seed(self.db, root)
        second = {t: self.count(t) for t in tables}
        self.assertEqual(first, second)
        self.assertEqual(self.count("facts"), 72)
        aliases = {r["host_alias"] for r in self.q("SELECT host_alias FROM machines")}
        self.assertEqual(aliases, {"rig-a", "rig-b"})

    # -- CLI ordering / subcommands ----------------------------------------
    def test_cli_db_after_subcommand(self):
        db2 = self.tmp / "after.db"
        rc = ingest.main(["init", "--db", str(db2)])
        self.assertEqual(rc, 0)
        self.assertTrue(db2.exists())
        rc = ingest.main(["--db", str(db2), "init"])
        self.assertEqual(rc, 0)

    def test_cli_subcommands_bench_result_prehoc_seed(self):
        db2 = self.tmp / "cli-all.db"
        self.assertEqual(ingest.main(["init", "--db", str(db2)]), 0)
        result_path = self.tmp / "cli-result.json"
        result_path.write_text(json.dumps(synthetic_result(False)))
        rc = ingest.main([
            "bench-result", str(result_path), "--role", "rig-a",
            "--db", str(db2),
        ])
        self.assertEqual(rc, 0)
        designs, sim = synthetic_prehoc()
        designs_path = self.tmp / "cli-designs.json"
        sim_path = self.tmp / "cli-sim.json"
        designs_path.write_text(json.dumps(designs))
        sim_path.write_text(json.dumps(sim))
        rc = ingest.main([
            "prehoc", "--designs", str(designs_path), "--sim", str(sim_path),
            "--db", str(db2),
        ])
        self.assertEqual(rc, 0)
        rc = ingest.main(["seed", "--db", str(db2)])
        self.assertEqual(rc, 0)
        conn = sqlite3.connect(str(db2))
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM bundle_designs").fetchone()[0], 1
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0], 72
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
