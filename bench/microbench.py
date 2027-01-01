#!/usr/bin/env python3
"""bench/microbench.py — dependency-free, model-driven benchmark harness (Phase 0).

Python 3 standard library only: no pip installs, no third-party modules.

        python3 bench/microbench.py bench/template.json            # full run
        python3 bench/microbench.py bench/template.json --check     # steps A+B only
        python3 bench/microbench.py bench/template.json --verbose

The harness answers two questions about a llama.cpp MoE server on this machine:

  1. At which thread count does single-request decode (tg) stop rising, i.e.
     become memory-bound?  (step C, read against the raw DRAM read bandwidth
     measured in step B)
  2. If requests are instead served concurrently through `--parallel n` server
     slots (continuous batching), how do aggregate pp/tg scale for n = 1/2/4?
     (step D — the *non-scaling* at n=2 and n=4 is the finding this harness
     exists to document)

Steps, always run in this order:

    A detect_arch()         CPU model, logical cores, avx/avx2/f16c/fma flags
    B probe_bw()            raw DRAM read bandwidth in GB/s (C probe, Python fallback)
    C sweep_threads()       -t sweep, one in-flight request per point -> pp, tg + verdict
    D measure_concurrent()  n = 1/2/4 simultaneous requests, one server with --parallel n
    E print_report()        final plain-text report + <out_dir>/result.json

Hard constraints encoded below:

  * Concurrency is always ONE llama-server started with `--parallel n` plus n
    *simultaneous* /v1/completions requests (continuous batching).  Never n
    separate server processes, never serialized requests.
  * Only the llama-server PID spawned by this process is ever signalled
    (subprocess.Popen(...).pid); there is no `pkill -f llama-server` anywhere.
  * `bench.concurrent` is a CONSTANT (CONCURRENT_LEVELS = (1, 2, 4)); V1 stops
    at 2 and 4 concurrent requests, so a template requesting anything else is
    rejected rather than silently widened.
  * `--check` runs steps A+B only, so the harness can be verified without a
    model file or a server binary.
"""

import argparse
import concurrent.futures
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# ------------------------------------------------------------------------------
# constants
# ------------------------------------------------------------------------------

# Concurrency levels measured in step D. A constant on purpose: V1 supports at
# most 2 and 4 concurrent slots, and a template may not widen this.
CONCURRENT_LEVELS = (1, 2, 4)

# Step-C verdict: a consecutive -t step whose relative tg gain is below this
# fraction means decode has stopped rising (memory-bound).
MEMORY_BOUND_DELTA = 0.02

# load_guard: refuse to start a server while the 1-min /proc/loadavg is >= this.
LOAD_GUARD_THRESHOLD = 0.5
LOAD_GUARD_TIMEOUT_S = 900.0
LOAD_GUARD_POLL_S = 5.0

# Server lifecycle / request timeouts.
HEALTH_TIMEOUT_S = 600.0
HEALTH_POLL_S = 1.0
HEALTH_REQUEST_TIMEOUT_S = 5.0
COMPLETION_TIMEOUT_S = 900.0
SERVER_TERM_TIMEOUT_S = 20.0
HTTP_OK = 200

# DRAM probe geometry.
BW_PROBE_BYTES = 1 << 30         # ~1 GiB anonymous mmap in the C probe
BW_PROBE_REPS = 3                # best of N single-pass streaming reads
BW_FALLBACK_BYTES = 256 << 20    # smaller: the Python fallback is interpreter-bound
GB_PER_SEC = 1e9                 # decimal GB/s, the convention DRAM specs use
C_COMPILER = "cc"
C_COMPILER_FLAGS = ("-O2", "-pthread")
C_PROBE_BUILD_TIMEOUT_S = 120.0
C_PROBE_RUN_TIMEOUT_S = 300.0

# Thread counts probed by the multi-threaded C bandwidth probe: a single core
# cannot saturate DRAM, so the reported peak GB/s is the max over these.  The
# list is capped at the machine's logical cores and the `nproc` count is added.
BW_THREAD_COUNTS = (1, 2, 4, 8, 16)

# /proc/cpuinfo flag names reported by step A.
CPU_FLAG_NAMES = ("avx", "avx2", "f16c", "fma")

# C probe: multi-threaded single-pass streaming read over an anonymous mmap
# buffer.  The buffer is faulted in with memset *before* timing so the number is
# DRAM read bandwidth and not first-touch page-fault cost.  For each thread count
# passed on the command line it spawns that many pthreads, each read-summing a
# disjoint slice of the buffer, joins them, times the parallel pass (best of
# __REPS__ reps) and prints aggregate bytes/sec.  Per-thread accumulators are
# printed as a checksum so -O2 cannot delete the loops.
C_BW_PROBE_SOURCE = r"""
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const unsigned long long *start;
    size_t words;
    unsigned long long acc;
} sum_task;

static void *sum_worker(void *arg) {
    sum_task *task = (sum_task *)arg;
    unsigned long long acc = 0;
    for (size_t i = 0; i < task->words; i++) acc += task->start[i];
    task->acc = acc;
    return NULL;
}

int main(int argc, char **argv) {
    size_t nbytes = __NBYTES__UL;
    unsigned char *buf = mmap(NULL, nbytes, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    memset(buf, 1, nbytes);

    size_t words = nbytes / sizeof(unsigned long long);
    const unsigned long long *p = (const unsigned long long *)buf;
    for (int ai = 1; ai < argc; ai++) {
        int threads = atoi(argv[ai]);
        if (threads < 1) threads = 1;
        if ((size_t)threads > words) threads = (int)words;
        double best_bps = 0.0;
        unsigned long long checksum = 0;
        for (int rep = 0; rep < __REPS__; rep++) {
            pthread_t *tids = malloc((size_t)threads * sizeof(pthread_t));
            sum_task *tasks = malloc((size_t)threads * sizeof(sum_task));
            if (tids == NULL || tasks == NULL) { perror("malloc"); return 1; }
            size_t chunk = words / (size_t)threads;
            double t0 = now_seconds();
            for (int t = 0; t < threads; t++) {
                size_t start = (size_t)t * chunk;
                size_t count = (t == threads - 1) ? words - start : chunk;
                tasks[t].start = p + start;
                tasks[t].words = count;
                tasks[t].acc = 0;
                if (pthread_create(&tids[t], NULL, sum_worker, &tasks[t]) != 0) {
                    perror("pthread_create");
                    return 1;
                }
            }
            unsigned long long acc = 0;
            for (int t = 0; t < threads; t++) {
                pthread_join(tids[t], NULL);
                acc += tasks[t].acc;
            }
            double t1 = now_seconds();
            free(tids);
            free(tasks);
            checksum = acc;
            double dt = t1 - t0;
            if (dt > 0.0) {
                double bps = (double)nbytes / dt;
                if (bps > best_bps) best_bps = bps;
            }
        }
        printf("threads=%d best_bytes_per_sec=%.0f checksum=%llu\n",
               threads, best_bps, checksum);
        fflush(stdout);
    }
    munmap(buf, nbytes);
    return 0;
}
"""


class BenchmarkError(RuntimeError):
    """A step could not produce a trustworthy measurement; main() exits non-zero."""


class _CompilerUnavailable(RuntimeError):
    """`cc` is not installed, so probe_bw() must use the Python fallback."""


def log(verbose, message):
    """Print a progress line when --verbose is on (always flushed for live logs)."""
    if verbose:
        print(f"  .. {message}", flush=True)


def expand_path(path):
    """Expand `~` and make the path absolute, so template paths work from any cwd."""
    return os.path.abspath(os.path.expanduser(str(path)))


# ------------------------------------------------------------------------------
# template loading / validation
# ------------------------------------------------------------------------------

def load_template(path):
    """Load the JSON template and validate every field the harness relies on.

    JSON has no comments, so `bench/template.json` documents itself in a `_help`
    object; that key is dropped from the returned dict. `bench.concurrent` must
    be exactly [1, 2, 4] — the concurrency levels are a V1 constant.
    """
    template_path = Path(expand_path(path))
    try:
        raw = template_path.read_text()
    except OSError as exc:
        raise BenchmarkError(f"cannot read template {template_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise BenchmarkError(f"template {template_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BenchmarkError(f"template {template_path} must be a JSON object")

    for section in ("model", "server", "bench"):
        if not isinstance(data.get(section), dict):
            raise BenchmarkError(f"template {template_path}: missing object '{section}'")

    model, server, bench = data["model"], data["server"], data["bench"]

    def _require(section_name, section_obj, key, kind, allow_none=False):
        if key not in section_obj:
            raise BenchmarkError(
                f"template {template_path}: missing '{section_name}.{key}'")
        value = section_obj[key]
        if value is None and allow_none:
            return None
        if kind is int and isinstance(value, bool):
            raise BenchmarkError(
                f"template {template_path}: '{section_name}.{key}' must be an integer, got a boolean")
        if not isinstance(value, kind):
            raise BenchmarkError(
                f"template {template_path}: '{section_name}.{key}' must be {kind.__name__}, "
                f"got {type(value).__name__}")
        return value

    _require("model", model, "path", str)
    _require("model", model, "ple", str, allow_none=True)
    for key in ("expert_count", "top_k", "blocks"):
        _require("model", model, key, int)

    _require("server", server, "binary", str)
    _require("server", server, "flags", str)
    _require("server", server, "host", str)
    _require("server", server, "port", int)

    threads = bench.get("threads")
    if not isinstance(threads, list) or not threads:
        raise BenchmarkError(
            f"template {template_path}: 'bench.threads' must be a non-empty list of integers")
    for value in threads:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BenchmarkError(
                f"template {template_path}: 'bench.threads' entries must be positive integers, got {value!r}")
    if threads != sorted(threads) or len(set(threads)) != len(threads):
        raise BenchmarkError(
            f"template {template_path}: 'bench.threads' must be strictly ascending, got {threads}")

    concurrent = bench.get("concurrent")
    if concurrent != list(CONCURRENT_LEVELS):
        raise BenchmarkError(
            f"template {template_path}: 'bench.concurrent' must be {list(CONCURRENT_LEVELS)} "
            f"(V1 constant), got {concurrent!r}")

    _require("bench", bench, "prompt", str)
    prompts = _require("bench", bench, "prompts", list)
    if not prompts:
        raise BenchmarkError(
            f"template {template_path}: 'bench.prompts' must be a non-empty list of strings")
    for value in prompts:
        if not isinstance(value, str) or not value:
            raise BenchmarkError(
                f"template {template_path}: 'bench.prompts' entries must be non-empty strings, "
                f"got {value!r}")
    if _require("bench", bench, "n_predict", int) < 1:
        raise BenchmarkError(f"template {template_path}: 'bench.n_predict' must be >= 1")
    if _require("bench", bench, "repeats", int) < 1:
        raise BenchmarkError(f"template {template_path}: 'bench.repeats' must be >= 1")
    _require("bench", bench, "load_guard", bool)
    _require("bench", bench, "out_dir", str)

    if not bench["prompt"]:
        raise BenchmarkError(f"template {template_path}: 'bench.prompt' must not be empty")

    data = {k: v for k, v in data.items() if k != "_help"}
    data["_template_path"] = str(template_path)
    return data


# ------------------------------------------------------------------------------
# A. detect_arch
# ------------------------------------------------------------------------------

def detect_arch():
    """Parse /proc/cpuinfo into {model_name, logical_cores, avx, avx2, f16c, fma}.

    Logical core count is the number of `processor:` entries (SMT siblings
    included, which is what `-t` counts).  The ISA booleans are the union of the
    `flags:` lines, so a mixed-machine parse can only over-report.  Prints the
    result and returns the dict.
    """
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError as exc:
        raise BenchmarkError(f"cannot read /proc/cpuinfo: {exc}") from exc

    model_name = ""
    logical_cores = 0
    flags = set()
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if key == "processor":
            logical_cores += 1
        elif key == "model name" and not model_name:
            model_name = value
        elif key == "flags":
            flags.update(value.split())

    if logical_cores == 0:
        raise BenchmarkError("/proc/cpuinfo has no 'processor' entries; cannot detect arch")

    arch = {
        "model_name": model_name or "unknown",
        "logical_cores": logical_cores,
        "flags_observed": sorted(flags),
    }
    for name in CPU_FLAG_NAMES:
        arch[name] = name in flags

    print(render_arch(arch), flush=True)
    return arch


def render_arch(arch):
    """Render the step-A section: CPU model, core count and the four ISA flags."""
    lines = ["[A] detect_arch  (/proc/cpuinfo)"]
    lines.append(f"  model          : {arch['model_name']}")
    lines.append(f"  logical cores  : {arch['logical_cores']}")
    flag_text = "  ".join(f"{name}={'yes' if arch[name] else 'no'}" for name in CPU_FLAG_NAMES)
    lines.append(f"  flags          : {flag_text}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# B. probe_bw
# ------------------------------------------------------------------------------

def probe_bw():
    """Raw DRAM read bandwidth in GB/s, measured multi-threaded.

    Preferred path: compile a small C probe with `cc -O2 -pthread` and run it for
    a short list of thread counts (BW_THREAD_COUNTS capped at the logical cores,
    plus `nproc`; each 1 GiB anonymous mmap, 1/T disjoint chunk per pthread,
    best of 3 parallel reps).  The reported `gbps` is the PEAK over those thread
    counts and `threads` is the per-thread-count table.  Only when `cc` is
    missing does this fall back to a pure-Python bytearray probe, whose number is
    single-threaded and interpreter-bound, so it is a lower bound on true
    bandwidth.  Prints the GB/s and returns the dict.
    """
    try:
        thread_counts = _bw_thread_counts()
        result = _probe_bw_c(thread_counts)
    except _CompilerUnavailable as exc:
        print(f"  note: {exc}; falling back to the pure-Python DRAM probe", flush=True)
        result = _probe_bw_python()

    print(render_bw(result), flush=True)
    return result


def _bw_thread_counts():
    """Thread counts to probe: BW_THREAD_COUNTS capped at logical cores, plus nproc."""
    logical = os.cpu_count() or 1
    counts = [threads for threads in BW_THREAD_COUNTS if threads <= logical]
    try:
        nproc = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        nproc = logical
    if nproc >= 1:
        counts.append(nproc)
    return sorted(set(counts))


def _probe_bw_c(thread_counts):
    """Compile and run the multi-threaded C read probe; raise _CompilerUnavailable if cc is missing."""
    with tempfile.TemporaryDirectory(prefix="microbench-bw-") as tmp:
        tmp_dir = Path(tmp)
        source_path = tmp_dir / "bw_probe.c"
        binary_path = tmp_dir / "bw_probe"
        source_path.write_text(
            C_BW_PROBE_SOURCE
            .replace("__NBYTES__", str(BW_PROBE_BYTES))
            .replace("__REPS__", str(BW_PROBE_REPS))
        )

        compile_cmd = [C_COMPILER, *C_COMPILER_FLAGS, "-o", str(binary_path), str(source_path)]
        try:
            compiled = subprocess.run(
                compile_cmd, capture_output=True, text=True,
                timeout=C_PROBE_BUILD_TIMEOUT_S, check=False)
        except FileNotFoundError as exc:
            raise _CompilerUnavailable(f"compiler '{C_COMPILER}' not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise BenchmarkError(
                f"compiling the DRAM probe timed out after {C_PROBE_BUILD_TIMEOUT_S:.0f}s") from exc
        if compiled.returncode != 0:
            raise BenchmarkError(
                f"compiling the DRAM probe failed (exit {compiled.returncode}):\n"
                f"{compiled.stderr.strip()}")

        try:
            run = subprocess.run(
                [str(binary_path), *[str(threads) for threads in thread_counts]],
                capture_output=True, text=True,
                timeout=C_PROBE_RUN_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired as exc:
            raise BenchmarkError(
                f"the DRAM probe did not finish within {C_PROBE_RUN_TIMEOUT_S:.0f}s") from exc
        if run.returncode != 0:
            raise BenchmarkError(
                f"the DRAM probe failed (exit {run.returncode}): {run.stderr.strip()}")

    samples = []
    for threads_text, bytes_text in re.findall(
            r"threads=(\d+) best_bytes_per_sec=(\d+)", run.stdout):
        bytes_per_sec = float(bytes_text)
        if not math.isfinite(bytes_per_sec) or bytes_per_sec <= 0.0:
            raise BenchmarkError(
                f"the DRAM probe reported a non-positive rate at T={threads_text}: {bytes_text}")
        samples.append({
            "threads": int(threads_text),
            "gbps": bytes_per_sec / GB_PER_SEC,
            "bytes_per_second": bytes_per_sec,
        })
    if not samples:
        raise BenchmarkError(
            f"the DRAM probe printed no 'threads=... best_bytes_per_sec=...' lines:\n{run.stdout}")

    by_threads = {sample["threads"]: sample for sample in samples}
    missing = [threads for threads in thread_counts if threads not in by_threads]
    if missing:
        raise BenchmarkError(f"the DRAM probe printed no result for T={missing}:\n{run.stdout}")
    peak = max(samples, key=lambda sample: sample["bytes_per_second"])

    return {
        "gbps": peak["gbps"],
        "bytes_per_second": peak["bytes_per_second"],
        "peak_threads": peak["threads"],
        "threads": samples,
        "method": f"{C_COMPILER} -O2 -pthread (multi-threaded, {len(samples)} thread counts)",
        "buffer_bytes": BW_PROBE_BYTES,
        "reps": BW_PROBE_REPS,
    }


def _probe_bw_python():
    """Pure-Python fallback: allocate a bytearray, sum it in a loop, best of 3 reps.

    Single-threaded.  `sum(bytearray)` runs through the interpreter's
    byte-iterator, so this is far below true DRAM bandwidth and is reported as a
    lower bound only.
    """
    nbytes = BW_FALLBACK_BYTES
    buf = bytearray(nbytes)
    best_bps = 0.0
    checksum = 0
    for _ in range(BW_PROBE_REPS):
        t0 = time.monotonic()
        total = 0
        for value in buf:
            total += value
        dt = time.monotonic() - t0
        checksum = total
        if dt > 0.0:
            best_bps = max(best_bps, nbytes / dt)
    if best_bps <= 0.0:
        raise BenchmarkError("the pure-Python DRAM probe measured no throughput")
    return {
        "gbps": best_bps / GB_PER_SEC,
        "bytes_per_second": best_bps,
        "peak_threads": 1,
        "threads": [],
        "method": "python-fallback (single-threaded, lower bound, interpreter-bound)",
        "buffer_bytes": nbytes,
        "reps": BW_PROBE_REPS,
        "checksum": checksum,
    }


def render_bw(result):
    """Render the step-B section: peak DRAM read bandwidth plus the per-thread table."""
    gib = result["buffer_bytes"] / float(1 << 30)
    lines = ["[B] probe_bw  (raw DRAM read bandwidth)"]
    if result.get("peak_threads") is not None:
        lines.append(f"  bandwidth      : {result['gbps']:.2f} GB/s (decimal GB), "
                     f"peak at T={result['peak_threads']} threads")
    else:
        lines.append(f"  bandwidth      : {result['gbps']:.2f} GB/s (decimal GB), single-threaded")
    lines.append(f"  method         : {result['method']}")
    lines.append(f"  buffer         : {gib:.2f} GiB, best of {result['reps']} single-pass reads")
    samples = result.get("threads") or []
    if samples:
        lines.append("  per-thread-count read bandwidth:")
        lines.append(f"    {'threads':>7}  {'GB/s':>8}")
        for sample in samples:
            lines.append(f"    {sample['threads']:>7}  {sample['gbps']:>8.2f}")
    else:
        lines.append("  per-thread-count read bandwidth: n/a (single-threaded fallback)")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# server lifecycle (shared by steps C and D)
# ------------------------------------------------------------------------------

def build_server_command(cfg, thread_count, parallel=None):
    """Build the llama-server argv for one run.

    Order: binary, model, [--ple], server.flags (split on whitespace),
    --host/--port, -t N, and --parallel n for step D.  The structured host/port
    and -t/--parallel arguments come last so they win over anything repeated in
    the free-form flags string.  Flags are split naively on whitespace, so they
    must not contain quoted arguments or paths with spaces.
    """
    model = cfg["model"]
    server = cfg["server"]
    command = [expand_path(server["binary"]), "-m", expand_path(model["path"])]
    if model.get("ple"):
        command += ["--ple", expand_path(model["ple"])]
    command += server["flags"].split()
    command += ["--host", server["host"], "--port", str(server["port"])]
    command += ["-t", str(thread_count)]
    if parallel is not None:
        command += ["--parallel", str(parallel)]
    return command


def wait_load_guard(verbose=False):
    """Block until the 1-min /proc/loadavg is below LOAD_GUARD_THRESHOLD.

    Raises BenchmarkError if the machine is still busy after LOAD_GUARD_TIMEOUT_S.
    """
    deadline = time.monotonic() + LOAD_GUARD_TIMEOUT_S
    while True:
        try:
            load1 = float(Path("/proc/loadavg").read_text().split()[0])
        except (OSError, ValueError, IndexError) as exc:
            raise BenchmarkError(f"cannot read the 1-min load from /proc/loadavg: {exc}") from exc
        if load1 < LOAD_GUARD_THRESHOLD:
            log(verbose, f"load_guard: 1-min load {load1:.2f} < {LOAD_GUARD_THRESHOLD}")
            return load1
        if time.monotonic() >= deadline:
            raise BenchmarkError(
                f"load_guard: 1-min load {load1:.2f} is still >= {LOAD_GUARD_THRESHOLD} "
                f"after {LOAD_GUARD_TIMEOUT_S:.0f}s; refusing to start the server")
        log(verbose, f"load_guard: 1-min load {load1:.2f} >= {LOAD_GUARD_THRESHOLD}, waiting")
        time.sleep(LOAD_GUARD_POLL_S)


def tail_file(path, max_lines=20):
    """Return the last `max_lines` lines of a server log, for error messages."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


class BenchmarkServer:
    """One llama-server process owned by this harness.

    Starts the process on __enter__, polls http://host:port/health until it
    returns 200 (failing on an early exit or on timeout), and on __exit__ signals
    only the PID this process spawned (SIGTERM, then SIGKILL).  Never signals any
    other llama-server on the machine.
    """

    def __init__(self, cfg, thread_count, parallel, log_path, verbose=False):
        self.cfg = cfg
        self.thread_count = thread_count
        self.parallel = parallel
        self.log_path = Path(log_path)
        self.verbose = verbose
        self.command = build_server_command(cfg, thread_count, parallel)
        self.process = None
        self.pid = None
        self.ready_seconds = None

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log(self.verbose, "launching: " + " ".join(self.command))
        with open(self.log_path, "wb") as log_file:
            try:
                self.process = subprocess.Popen(
                    self.command, stdout=log_file, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL)
            except OSError as exc:
                raise BenchmarkError(
                    f"cannot start llama-server ({self.command[0]}): {exc}") from exc
        self.pid = self.process.pid
        log(self.verbose, f"llama-server pid {self.pid}, log {self.log_path}")
        try:
            self.ready_seconds = self._wait_healthy()
        except BenchmarkError:
            stop_server(self.process)
            raise
        log(self.verbose, f"llama-server pid {self.pid} healthy after {self.ready_seconds:.1f}s")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stop_server(self.process)
        return False

    def _wait_healthy(self):
        """Poll /health until HTTP 200; raise BenchmarkError on early exit or timeout."""
        server = self.cfg["server"]
        url = f"http://{server['host']}:{server['port']}/health"
        started = time.monotonic()
        deadline = started + HEALTH_TIMEOUT_S
        last_error = "no response yet"
        while True:
            if self.process.poll() is not None:
                raise BenchmarkError(
                    f"llama-server (pid {self.pid}) exited early with code "
                    f"{self.process.returncode} before becoming healthy; log {self.log_path}\n"
                    f"{tail_file(self.log_path)}")
            try:
                with urllib.request.urlopen(url, timeout=HEALTH_REQUEST_TIMEOUT_S) as response:
                    if response.status == HTTP_OK:
                        return time.monotonic() - started
                    last_error = f"HTTP {response.status}"
            except OSError as exc:
                # HTTPError (503 while loading) and connection resets are both OSError.
                last_error = str(exc)
            if time.monotonic() >= deadline:
                raise BenchmarkError(
                    f"llama-server (pid {self.pid}) was not healthy at {url} within "
                    f"{HEALTH_TIMEOUT_S:.0f}s (last error: {last_error}); log {self.log_path}\n"
                    f"{tail_file(self.log_path)}")
            if self.verbose and int(time.monotonic() - started) % 10 == 0:
                log(self.verbose, f"waiting for /health ({last_error})")
            time.sleep(HEALTH_POLL_S)


def stop_server(process):
    """Stop only the llama-server process this harness spawned, by PID."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=SERVER_TERM_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=SERVER_TERM_TIMEOUT_S)


# ------------------------------------------------------------------------------
# completion requests
# ------------------------------------------------------------------------------

def post_completion(host, port, prompt, n_predict):
    """POST one non-streaming /v1/completions request at temperature 0.

    `cache_prompt` is turned off so every request re-prefills the whole prompt;
    with llama.cpp's default per-slot prompt caching, repeat measurements would
    otherwise report a near-zero pp.  Returns (payload, wall_seconds).
    """
    url = f"http://{host}:{port}/v1/completions"
    body = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": 0.0,
        "cache_prompt": False,
        "stream": False,
    }
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=COMPLETION_TIMEOUT_S) as response:
            raw = response.read()
    except OSError as exc:
        raise BenchmarkError(
            f"completion request to {url} failed or timed out after "
            f"{COMPLETION_TIMEOUT_S:.0f}s: {exc}") from exc
    wall_seconds = time.monotonic() - started
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise BenchmarkError(f"completion response from {url} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise BenchmarkError(f"completion response from {url} is not a JSON object")
    return payload, wall_seconds


def extract_timings(payload, url=""):
    """Pull pp, tg and token counts out of a /v1/completions response.

    llama-server reports `timings.prompt_per_second` (pp) and
    `timings.predicted_per_second` (tg); `timings.prompt_n` / `predicted_n` give
    the token counts, with `usage` as a fallback.
    """
    timings = payload.get("timings")
    usage = payload.get("usage")
    if not isinstance(timings, dict):
        raise BenchmarkError(f"completion response {url} has no 'timings' object")
    if not isinstance(usage, dict):
        usage = {}

    pp = _require_finite(timings.get("prompt_per_second"), "timings.prompt_per_second", url)
    tg = _require_finite(timings.get("predicted_per_second"), "timings.predicted_per_second", url)

    prompt_tokens = timings.get("prompt_n", usage.get("prompt_tokens"))
    predicted_tokens = timings.get("predicted_n", usage.get("completion_tokens"))
    if prompt_tokens is None:
        raise BenchmarkError(
            f"completion response {url} reports neither timings.prompt_n nor usage.prompt_tokens")
    return {
        "prompt_per_second": pp,
        "predicted_per_second": tg,
        "prompt_tokens": int(prompt_tokens),
        "predicted_tokens": int(predicted_tokens) if predicted_tokens is not None else 0,
    }


def _require_finite(value, name, url=""):
    """Coerce a reported rate to float and reject missing/zero/non-finite values."""
    if value is None:
        raise BenchmarkError(f"completion response {url} has no {name}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BenchmarkError(f"completion response {url} has non-numeric {name}: {value!r}") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise BenchmarkError(
            f"completion response {url} reported a non-positive {name}: {number!r} "
            f"(a cached prompt would explain a zero prompt rate)")
    return number


# ------------------------------------------------------------------------------
# C. sweep_threads
# ------------------------------------------------------------------------------

def sweep_threads(cfg, out_dir, verbose=False):
    """Sweep -t: one llama-server per thread count, one in-flight request at a time.

    For each `-t` in bench.threads the harness starts llama-server, waits for
    /health, issues `repeats` single /v1/completions requests (one at a time, so
    the measurement is single-request throughput), keeps the median pp and tg,
    and kills the server by PID.  Prints the table and returns
    {rows, memory_bound} where `memory_bound` is the step-C verdict: the `-t`
    after which tg stops rising (see memory_bound_verdict()).
    """
    bench = cfg["bench"]
    server = cfg["server"]
    rows = []
    print("[C] sweep_threads  (one request at a time, temperature 0)", flush=True)
    for thread_count in bench["threads"]:
        if bench["load_guard"]:
            wait_load_guard(verbose)
        log_path = Path(out_dir) / "logs" / f"sweep-t{thread_count}.log"
        with BenchmarkServer(cfg, thread_count, None, log_path, verbose) as server_handle:
            pp_values = []
            tg_values = []
            wall_values = []
            prompt_token_samples = []
            for repeat in range(bench["repeats"]):
                payload, wall_seconds = post_completion(
                    server["host"], server["port"], bench["prompt"], bench["n_predict"])
                timings = extract_timings(payload, f"(sweep t={thread_count} repeat={repeat})")
                pp_values.append(timings["prompt_per_second"])
                tg_values.append(timings["predicted_per_second"])
                wall_values.append(wall_seconds)
                prompt_token_samples.append(timings["prompt_tokens"])
                log(verbose, f"t={thread_count} rep={repeat + 1}: "
                             f"pp={timings['prompt_per_second']:.2f} "
                             f"tg={timings['predicted_per_second']:.2f} wall={wall_seconds:.2f}s")
            ready_seconds = server_handle.ready_seconds
        row = {
            "threads": thread_count,
            "pp_median": statistics.median(pp_values),
            "tg_median": statistics.median(tg_values),
            "wall_median_s": statistics.median(wall_values),
            "pp_samples": pp_values,
            "tg_samples": tg_values,
            "prompt_tokens": int(statistics.median(prompt_token_samples)),
            "repeats": bench["repeats"],
            "server_ready_s": round(ready_seconds, 2),
        }
        rows.append(row)
        print(f"  t={row['threads']:<3d} pp={row['pp_median']:9.2f} tok/s  "
              f"tg={row['tg_median']:8.2f} tok/s  wall={row['wall_median_s']:7.2f}s  "
              f"(median of {row['repeats']})", flush=True)

    verdict = memory_bound_verdict(rows)
    print(render_sweep_verdict(verdict, rows), flush=True)
    return {"rows": rows, "memory_bound": verdict}


def memory_bound_verdict(rows):
    """Return the `-t` after which tg stops rising, or None if it never plateaus.

    Walking the ascending thread counts, the first consecutive step whose
    relative tg gain is below MEMORY_BOUND_DELTA marks the thread count at which
    decode has become memory-bound: adding threads past it buys < 2% decode.
    """
    for previous, following in zip(rows, rows[1:]):
        if previous["tg_median"] <= 0.0:
            continue
        delta = (following["tg_median"] - previous["tg_median"]) / previous["tg_median"]
        if delta < MEMORY_BOUND_DELTA:
            return {
                "threads": previous["threads"],
                "next_threads": following["threads"],
                "tg_delta_fraction": delta,
                "threshold": MEMORY_BOUND_DELTA,
            }
    return None


def render_sweep_verdict(verdict, rows):
    """Render the step-C verdict (the memory-bound thread count)."""
    if not rows:
        return "  verdict        : no sweep rows"
    if verdict is None:
        best = max(rows, key=lambda row: row["tg_median"])
        return (f"  verdict        : tg still rising across the whole sweep "
                f"(no step below {MEMORY_BOUND_DELTA:.0%}); best tg={best['tg_median']:.2f} tok/s "
                f"at t={best['threads']}")
    return (f"  verdict        : memory-bound from t={verdict['threads']} "
            f"(tg gain to t={verdict['next_threads']} is {verdict['tg_delta_fraction']:+.1%}, "
            f"below the {verdict['threshold']:.0%} threshold)")


def render_sweep(sweep):
    """Render the step-C section: the -t sweep table and its verdict."""
    lines = ["[C] sweep_threads  (single request, temperature 0, median of repeats)"]
    lines.append(f"  {'-t':>4}  {'pp (tok/s)':>12}  {'tg (tok/s)':>12}  {'wall (s)':>10}  {'ready (s)':>10}")
    for row in sweep["rows"]:
        lines.append(
            f"  {row['threads']:>4}  {row['pp_median']:>12.2f}  {row['tg_median']:>12.2f}  "
            f"{row['wall_median_s']:>10.2f}  {row['server_ready_s']:>10.2f}")
    lines.append(render_sweep_verdict(sweep["memory_bound"], sweep["rows"]))
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# D. measure_concurrent
# ------------------------------------------------------------------------------

def measure_concurrent(cfg, out_dir, thread_count, verbose=False):
    """Measure aggregate pp/tg for n = 1/2/4 simultaneous requests.

    For each n in CONCURRENT_LEVELS the harness starts ONE llama-server with
    `--parallel n` added (continuous batching over n server slots), waits for
    /health, then fires n *simultaneous* /v1/completions requests through a
    ThreadPoolExecutor and times the batch from the first request issued to the
    last response returned.  Request i of a batch sends `bench.prompts[i]`, a
    distinct prompt, so the n requests select different experts instead of
    decoding identical tokens.  Repeats are n-request batches against the same
    server, so the server is started once per n.

        aggregate tg = sum(per-request predicted_per_second)  # decode-only, tok/s
        aggregate pp = sum(per-request prompt_per_second)     # prefill-only, tok/s

    Both are sums over the n batched requests of llama-server's per-request
    phase rates, so prefill and decode are never mixed into one wall time.  The
    batch wall (prefill+decode) is kept as separate context in `wall_seconds`.
    Per-request timings are kept as well.
    Prints the table; returns {rows, scaling, threads}.
    """
    bench = cfg["bench"]
    server = cfg["server"]
    rows = []
    prompts = bench["prompts"]
    for n in CONCURRENT_LEVELS:
        if len(prompts) < n:
            raise BenchmarkError(
                f"'bench.prompts' has {len(prompts)} prompts but concurrency level n={n} "
                f"needs at least {n} distinct prompts (one per simultaneous request)")
    print(f"[D] measure_concurrent  (-t {thread_count}, --parallel n, "
          f"n in {list(CONCURRENT_LEVELS)})", flush=True)
    for n in CONCURRENT_LEVELS:
        if bench["load_guard"]:
            wait_load_guard(verbose)
        log_path = Path(out_dir) / "logs" / f"concurrent-n{n}.log"
        with BenchmarkServer(cfg, thread_count, n, log_path, verbose) as server_handle:
            batches = []
            for repeat in range(bench["repeats"]):
                batch = fire_concurrent_batch(
                    server["host"], server["port"], prompts[:n],
                    bench["n_predict"], n, verbose)
                batches.append(batch)
                log(verbose, f"n={n} rep={repeat + 1}: wall={batch['wall_seconds']:.2f}s "
                             f"aggregate pp={batch['aggregate_pp']:.2f} "
                             f"aggregate tg={batch['aggregate_tg']:.2f}")
            ready_seconds = server_handle.ready_seconds
        rows.append({
            "n": n,
            "aggregate_pp_median": statistics.median(b["aggregate_pp"] for b in batches),
            "aggregate_tg_median": statistics.median(b["aggregate_tg"] for b in batches),
            "wall_median_s": statistics.median(b["wall_seconds"] for b in batches),
            "pp_samples": [b["aggregate_pp"] for b in batches],
            "tg_samples": [b["aggregate_tg"] for b in batches],
            "per_request": batches[-1]["per_request"],
            "prompt_tokens": batches[-1]["prompt_tokens"],
            "repeats": bench["repeats"],
            "server_ready_s": round(ready_seconds, 2),
        })
        row = rows[-1]
        print(f"  n={row['n']:<2d} aggregate pp={row['aggregate_pp_median']:9.2f} tok/s (prefill, Σ per-request)  "
              f"aggregate tg={row['aggregate_tg_median']:8.2f} tok/s (decode, Σ per-request)  "
              f"wall={row['wall_median_s']:7.2f}s  "
              f"(median of {row['repeats']})", flush=True)

    scaling = concurrency_scaling(rows)
    print(render_concurrent_verdict(scaling), flush=True)
    return {"rows": rows, "scaling": scaling, "threads": thread_count}


def fire_concurrent_batch(host, port, prompts, n_predict, n, verbose=False):
    """Fire n SIMULTANEOUS /v1/completions requests at one --parallel n server.

    `prompts` is a list of at least n prompts; request i POSTs `prompts[i]`, so
    the n simultaneous requests are distinct and select different experts.  All
    n requests are submitted to the ThreadPoolExecutor before any result is
    collected, so the server sees n overlapping requests and batches them.
    Returns the batch wall time, aggregate pp/tg and the per-request timings.

    aggregate_tg = sum(predicted_per_second) over the n requests (decode-only),
    aggregate_pp = sum(prompt_per_second) over the n requests (prefill-only).
    `wall_seconds` is the batch wall (prefill+decode) and is reported separately.
    """
    def _one_request(index):
        payload, wall_seconds = post_completion(host, port, prompts[index], n_predict)
        timings = extract_timings(payload, f"(concurrent n={n} request={index})")
        return {
            "index": index,
            "wall_seconds": wall_seconds,
            "prompt_per_second": timings["prompt_per_second"],
            "predicted_per_second": timings["predicted_per_second"],
            "prompt_tokens": timings["prompt_tokens"],
            "predicted_tokens": timings["predicted_tokens"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        batch_started = time.monotonic()
        futures = [pool.submit(_run_timed_request, _one_request, index)
                   for index in range(n)]
        outcomes = [future.result() for future in futures]
        batch_finished = time.monotonic()

    starts = [outcome["started"] for outcome in outcomes]
    returns = [outcome["returned"] for outcome in outcomes]
    wall_seconds = max(returns) - min(starts)
    if wall_seconds <= 0.0:
        raise BenchmarkError(f"concurrent batch n={n} measured a non-positive wall time")

    per_request = [outcome["result"] for outcome in outcomes]
    prompt_tokens_total = sum(item["prompt_tokens"] for item in per_request)
    aggregate_pp = sum(item["prompt_per_second"] for item in per_request)
    aggregate_tg = sum(item["predicted_per_second"] for item in per_request)
    log(verbose, f"n={n}: wall={wall_seconds:.2f}s (outer "
                 f"{batch_finished - batch_started:.2f}s), tokens={prompt_tokens_total}")
    return {
        "n": n,
        "wall_seconds": wall_seconds,
        "aggregate_pp": aggregate_pp,
        "aggregate_tg": aggregate_tg,
        "prompt_tokens": int(statistics.median(
            item["prompt_tokens"] for item in per_request)),
        "per_request": per_request,
    }


def _run_timed_request(worker, index):
    """Run one concurrent request, stamping its own start/return times."""
    started = time.monotonic()
    result = worker(index)
    returned = time.monotonic()
    return {"started": started, "returned": returned, "result": result}


def concurrency_scaling(rows):
    """Compare aggregate pp/tg at n>1 against n=1 to expose the non-scaling.

    Ideal continuous batching would scale aggregate throughput by n; a
    memory-bound server instead keeps aggregate tg roughly flat past n=1.  The
    `scaling` factors below are (aggregate at n) / (aggregate at n=1), where both
    aggregates are the Σ per-request phase rates computed by
    fire_concurrent_batch() (`aggregate_pp_median`, `aggregate_tg_median`).
    """
    if not rows:
        return None
    baseline = next((row for row in rows if row["n"] == 1), rows[0])
    factors = []
    for row in rows:
        if row["n"] == baseline["n"]:
            continue
        factors.append({
            "n": row["n"],
            "pp_vs_n1": row["aggregate_pp_median"] / baseline["aggregate_pp_median"],
            "tg_vs_n1": row["aggregate_tg_median"] / baseline["aggregate_tg_median"],
            "ideal": float(row["n"]),
        })
    return {
        "baseline_n": baseline["n"],
        "baseline_pp": baseline["aggregate_pp_median"],
        "baseline_tg": baseline["aggregate_tg_median"],
        "factors": factors,
    }


def render_concurrent_verdict(scaling):
    """Render the step-D verdict: how far aggregate throughput sits below ideal scaling."""
    if not scaling:
        return "  verdict        : no concurrency rows"
    parts = []
    for factor in scaling["factors"]:
        parts.append(
            f"n={factor['n']}: tg scaling {factor['tg_vs_n1']:.2f}x of ideal {factor['ideal']:.0f}x, "
            f"pp {factor['pp_vs_n1']:.2f}x")
    return "  verdict        : " + "; ".join(parts)


def render_concurrent(concurrent):
    """Render the step-D section: aggregate pp/tg at n = 1/2/4 plus per-request detail."""
    lines = [f"[D] measure_concurrent  (-t {concurrent['threads']}, one server per n with "
             f"--parallel n, n simultaneous requests)"]
    lines.append("  agg pp = prefill tok/s, Σ per-request; agg tg = decode tok/s, Σ per-request; "
                 "wall = batch wall (prefill+decode), context only")
    lines.append(f"  {'n':>2}  {'agg pp (prefill tok/s, Σ per-request)':>39}  "
                 f"{'agg tg (decode tok/s, Σ per-request)':>36}  "
                 f"{'wall (s)':>10}  {'ready (s)':>10}")
    for row in concurrent["rows"]:
        lines.append(
            f"  {row['n']:>2}  {row['aggregate_pp_median']:>39.2f}  "
            f"{row['aggregate_tg_median']:>36.2f}  {row['wall_median_s']:>10.2f}  "
            f"{row['server_ready_s']:>10.2f}")
    lines.append(render_concurrent_verdict(concurrent["scaling"]))
    lines.append("  per-request timings (last repeat):")
    lines.append(f"    {'n':>2}  {'req':>3}  {'pp (tok/s)':>10}  {'tg (tok/s)':>10}  "
                 f"{'wall (s)':>10}")
    for row in concurrent["rows"]:
        for item in row["per_request"]:
            lines.append(
                f"    {row['n']:>2}  {item['index']:>3}  {item['prompt_per_second']:>10.2f}  "
                f"{item['predicted_per_second']:>10.2f}  {item['wall_seconds']:>10.2f}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# E. final report + result.json
# ------------------------------------------------------------------------------

def print_report(result):
    """Print the final plain-text report, one section per step."""
    print("\n" + "=" * 78, flush=True)
    print("FINAL REPORT", flush=True)
    print("=" * 78, flush=True)
    sections = [render_arch(result["arch"]), render_bw(result["bw"])]
    if result.get("sweep"):
        sections.append(render_sweep(result["sweep"]))
    if result.get("concurrent"):
        sections.append(render_concurrent(result["concurrent"]))
    for section in sections:
        print(section, flush=True)
        print(flush=True)
    if result.get("check_only"):
        print("  (--check: step A+B only, no model was loaded and no server was started)",
              flush=True)
    else:
        print(f"  JSON summary   : {result['result_path']}", flush=True)


def write_result_json(cfg, result):
    """Dump the JSON summary to <out_dir>/result.json and return its path."""
    out_dir = Path(expand_path(cfg["bench"]["out_dir"]))
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BenchmarkError(f"cannot create out_dir {out_dir}: {exc}") from exc
    result_path = out_dir / "result.json"
    try:
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    except OSError as exc:
        raise BenchmarkError(f"cannot write {result_path}: {exc}") from exc
    return str(result_path)


def run_benchmarks(cfg, check_only=False, verbose=False):
    """Run the requested steps in order and return the assembled result dict.

    Order: A detect_arch -> B probe_bw -> (unless --check) C sweep_threads ->
    D measure_concurrent -> result.json.  --check stops after step B so the
    harness can be verified without a model.
    """
    out_dir = Path(expand_path(cfg["bench"]["out_dir"]))
    result = {
        "template": cfg.get("_template_path"),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "check_only": check_only,
        "model": {
            "path": cfg["model"]["path"],
            "ple": cfg["model"]["ple"],
            "expert_count": cfg["model"]["expert_count"],
            "top_k": cfg["model"]["top_k"],
            "blocks": cfg["model"]["blocks"],
        },
        "server": {
            "binary": cfg["server"]["binary"],
            "flags": cfg["server"]["flags"],
            "host": cfg["server"]["host"],
            "port": cfg["server"]["port"],
        },
        "bench": {
            "threads": cfg["bench"]["threads"],
            "concurrent": list(CONCURRENT_LEVELS),
            "n_predict": cfg["bench"]["n_predict"],
            "repeats": cfg["bench"]["repeats"],
            "load_guard": cfg["bench"]["load_guard"],
            "out_dir": cfg["bench"]["out_dir"],
            "prompt_chars": len(cfg["bench"]["prompt"]),
        },
    }

    result["arch"] = detect_arch()
    result["bw"] = probe_bw()

    if not check_only:
        result["sweep"] = sweep_threads(cfg, out_dir, verbose)
        verdict = result["sweep"]["memory_bound"]
        # Step D runs at the memory-bound -t found in step C: the question is
        # whether concurrency scales once a single request is already
        # bandwidth-limited.  With no plateau, use the largest configured -t.
        thread_count = (verdict["threads"] if verdict
                        else max(cfg["bench"]["threads"]))
        result["sweep"]["concurrent_threads"] = thread_count
        result["concurrent"] = measure_concurrent(cfg, out_dir, thread_count, verbose)

    result["result_path"] = write_result_json(cfg, result)
    return result


def main(argv=None):
    """Parse args, run the harness, print the final report; exit non-zero on failure."""
    parser = argparse.ArgumentParser(
        description="Dependency-free llama.cpp MoE microbenchmark harness "
                    "(arch, DRAM bandwidth, -t sweep, n=1/2/4 concurrency).")
    parser.add_argument("template", help="path to a filled copy of bench/template.json")
    parser.add_argument("--check", action="store_true",
                        help="run only detect_arch + probe_bw (no model, no server)")
    parser.add_argument("--verbose", action="store_true",
                        help="print llama-server command lines and step progress; "
                             "per-request timings are in the final report and "
                             "log tails are shown on server failure")
    args = parser.parse_args(argv)

    try:
        cfg = load_template(args.template)
        result = run_benchmarks(cfg, check_only=args.check, verbose=args.verbose)
    except BenchmarkError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr, flush=True)
        return 130

    print_report(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
