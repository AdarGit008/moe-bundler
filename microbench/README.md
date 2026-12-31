# microbench — Phase-0 expert-GEMM memory-layout microbenchmark + cost model

Standalone harness for the Phase-0 pre-hoc assessment (workstream C in
`docs/phases/phase-0-pre-hoc.md`). It estimates, **before any llama.cpp/Strata
source change**, how much of low-concurrency MoE decode time is memory-layout
sensitive and calibrates a simple cost model.

Reference shape is Qwen4-35B-A3B per expert (per `docs/SSOT.md`):

- 3 GEMMs per expert: `gate` 2048→512, `up` 2048→512, `down` 512→2048
  (gate+up are stored contiguously as the fused `gate_up` block, 1024×2048).
- Expert weights: 3,145,728 params; with IQ3_XXS (3.0625 bpw) = **1,204,224 B**
  per expert (1.1484 MiB, an *estimate* until GGUF metadata confirms it).
- Active experts per layer: `E=8` (one token's top-8), configurable.
- Decode row counts `n` (rows fed to each expert GEMM): 1, 2, 4, 8, 16, 32.

## Two approaches (both implemented)

| approach | binary | weights | status |
|---|---|---|---|
| **faithful** | `build/mb_ggml` | real **IQ3_XXS** via llama.cpp's `ggml` CPU backend (`ggml_mul_mat`, multithreaded ggml kernels) | preferred when a llama.cpp build with ggml headers/libs is found |
| **proxy** | `build/mb_proxy` | dense **f32** GEMM of the same shapes, same layouts/addresses | clearly labeled **layout-only proxy** fallback |

`run.sh` prefers the faithful path: if `build/mb_ggml` was built it is used by
default; otherwise the proxy is used. `--approach both` runs both (useful to
compare the layout effect in the dense proxy against the quantized ggml path).

Why the faithful path is preferred: it uses the actual IQ3_XXS quantization
bytes (3.0625 bpw), ggml's actual quantized matmul/threading behavior and the
actual 1.15 MiB expert size. The proxy exists so the layout comparison is still
possible on machines without a llama.cpp build: it keeps shapes, FLOPs, active
sets, bundle layout and addresses identical but its absolute times and its
memory/compute crossover are **not transferable** to IQ3_XXS (dense f32 moves
4 bytes/param vs 0.383 bytes/param for IQ3_XXS).

## Build

Requirements: 64-bit Linux, `cc`/`c++` (C11), POSIX threads, `python3`
(stdlib only) for `analyze.py`. No CMake needed; `build.sh` invokes the compiler
directly. No machine-specific flags are used (`-O3` only).

```bash
cd microbench
./build.sh
```

`build.sh` always builds `build/mb_proxy`, `build/mb_core_test`, and tries to
build the faithful `build/mb_ggml`. ggml discovery searches, in order:
`GGML_INCLUDE_DIR` / `GGML_LIB_DIR`, `GGML_ROOT`, `LLAMA_CPP_DIR`,
`$HOME/llama.cpp`, `/opt/llama.cpp`, `/usr/local/llama.cpp`
(headers in `<root>/ggml/include/ggml.h`; shared or static `libggml*` under
`<root>/build/bin`, `<root>/build/ggml/src`, `<root>/build/lib`, `<root>/build`).
If ggml is absent or the faithful binary fails to compile/link, the proxy is
still built and `run.sh` falls back to it (a log is left in
`build/ggml_build.log`). If llama.cpp was built with `GGML_BACKEND_DL=ON`, the
CPU backend symbols may not be linkable; the policy is to fall back to the
proxy.

Tests (unit tests + tiny proxy and ggml smoke runs; no benchmark measurements):

```bash
./test.sh
```

## Run (exact command sequence for head agents)

**Do not run this until the orchestrator gates microbench measurements.**
On the machine with the llama.cpp build (e.g. `vps-srv`, `~/llama.cpp`):

```bash
cd ~/expert-router/microbench        # repo checkout path on that machine
./build.sh                           # auto-detects ~/llama.cpp; builds mb_ggml + mb_proxy
./test.sh                            # optional pre-flight: unit + tiny smoke checks
./run.sh --approach auto --out-dir results
cat results/cost_model.md            # calibrated cost model + predicted table
```

- `--approach auto` (default) runs the faithful IQ3_XXS harness if
  `build/mb_ggml` exists, else the dense proxy.
- `--approach both` runs both `ggml` and `proxy` CSVs and analyses both.
- `--quick` shortens iteration counts for a smoke run.
- `--ggml-root /path/to/llama.cpp` (or `GGML_ROOT=... ./build.sh`) points the
  build at a specific llama.cpp tree.
- Any other option is passed to the harness, e.g.
  `./run.sh --rows 1,2,4,8 --threads 1,4,8 --modes scattered,bundle` or
  `./run.sh --approach proxy --rows 1,4,16 --iters 10 --bw-probe-mb 256`.

Without a llama.cpp build (proxy fallback):

```bash
cd microbench
./build.sh                           # prints "ggml not available ... proxy will be used"
./run.sh --approach proxy --out-dir results
```

Outputs (in `--out-dir`, default `microbench/results/`, git-ignored):
`ggml.csv` and/or `proxy.csv`, `cost_model.md`, `cost_model.json`.

### Harness CLI (both binaries)

```
--rows LIST       rows per expert GEMM (1..64)        [1,2,4,8,16,32]
--layers N        layers per timed iteration          [4]
--experts N       active experts per layer            [8]
--threads LIST    worker threads, list or 'auto'      [1,2,4,8] ('auto': 1,2,4,8,12,nproc)
--modes LIST      scattered,bundle,bundle-hot         [all]
--bundles N       bundle layout B                     [32]
--bundle-k N      experts per layer per bundle K      [16]
--bundle-m N      layers per bundle m                 [4]
--seed N          deterministic active-set seed       [1234]
--iters N         timed iterations, 0 = auto target   [0]
--warmup N        warmup iterations per config        [2]
--target-ms N     auto-iteration target per config    [200]
--bw-probe-mb N   streaming read-bandwidth probe MiB  [256] (0 disables)
--out PATH        CSV output path (default stdout)
```

Bundle constraints: `1 <= K <= 256`, `B*K >= 256` (so every expert is covered
by at least one bundle per layer), `experts <= K` for `bundle-hot`. Default
`B=32, K=16` gives replication `r = B*K/256 = 2`.

## Memory layouts (which mode uses which)

All expert copies live at explicit addresses in a sparse `mmap(MAP_NORESERVE)`
arena: only touched expert pages become resident. The **address arithmetic is
shared by both approaches** (`src/mb_core.c`), so the proxy and faithful paths
place the same active experts at the same layout offsets. 64-bit address space
is required; virtual sizes are small compared to the 128 TiB user VA
(defaults: scattered ~1.2 GiB VA for ggml / ~12 GiB VA for dense proxy;
bundles ~2.5 GiB VA for ggml / ~24 GiB VA for dense proxy), while resident
memory is only the touched expert copies (roughly tens of MiB for ggml,
hundreds of MiB for proxy, per mode).

`scattered` — **baseline, today's single-copy layout**
- One copy of each of the 256 experts per layer.
- Expert `e` at layer `l`: `(l * 256 + e) * expert_bytes`; layers are separate
  regions ~256 experts apart (as in a single-copy GGUF expert tensor stack).
- Active experts per layer are a deterministic sorted random 8-subset
  (`--seed`), identical to the `bundle` mode active set.

`bundle` — **duplicated contiguous multi-layer bundles (v1 candidate)**
- `B` bundles, each holding `K` expert slots for each of `m` consecutive layers.
- At layer `l`, bundle `b` covers experts
  `(b*K + l*37 + slot) mod 256` for `slot` in `[0,K)`. With default
  `B=32, K=16`, each expert has 2 duplicated copies per layer (`r=2`).
- Physical layout is contiguous: sector (m layers) → bundle → layer block
  (`K` experts) → slot. Experts served together from one bundle are adjacent
  in memory, and consecutive layers of the same bundle are adjacent.
- Chooser: per layer, greedy max-coverage over the 8 active experts; experts
  covered by the chosen bundle are served from its copy, remaining experts are
  served from the next greedy bundle, etc. `rounds_per_layer` records the mean
  number of bundles used per layer. Execution order groups experts by bundle
  then slot.

`bundle-hot` — **hot-bundle cache / best case**
- The 8 active experts of each layer are drawn from slots of bundle 0 (same
  bundle across layers), i.e. all active weights are inside one contiguous
  multi-layer bundle. `rounds_per_layer = 1`. This is the best-case
  contiguity point, not a realistic chooser outcome.

`scattered` and `bundle` use the **same active expert ids** and **same weight
bytes** (deterministic data per `(layer, expert)`); only addresses and
execution order within a layer differ. Their `checksum` column is therefore
identical (tested), while `bundle-hot` uses a different active set and differs.

## What each metric means (CSV columns)

One row per `(approach, mode, threads, rows)` benchmark point, plus
`kind=bandwidth` and `kind=overhead` probe rows.

- `approach`: `ggml` (faithful IQ3_XXS) or `proxy` (dense f32 layout-only proxy).
- `kind`: `bench`, `bandwidth` (streaming read-sum probe), `overhead` (tiny-GEMM
  per-expert dispatch/fixed-cost probe).
- `mode`: `scattered`, `bundle`, `bundle-hot`, or probe labels `read-sum`,
  `tiny-gemm`.
- `threads`, `layers`, `experts_per_layer`, `rows`, `bundles`, `bundle_k`,
  `bundle_m`, `iters`: configuration.
- `rounds_per_layer`: mean bundles touched per layer by the greedy chooser
  (0 for scattered, 1 for bundle-hot).
- `time_ms_per_expert`: total timed loop time / (iters × layers × active experts).
- `time_ms_per_layer`: total timed loop time / iters (all active experts across
  all layers in the plan).
- `experts_per_sec`: aggregate expert GEMM invocations per second
  (iters × layers × experts / seconds).
- `rows_per_sec`: aggregate expert-row throughput = `experts_per_sec × rows`.
- `bytes_per_expert_weights`: weight bytes actually read per expert call by
  that approach: 1,204,224 (IQ3_XXS, ggml) or 12,582,912 (dense f32, proxy).
- `bytes_per_expert_quant_est`: IQ3_XXS expert byte estimate (1,204,224) for
  both approaches.
- `bytes_touched_weights_per_iter`: `layers × experts × bytes_per_expert_weights`
  (weight bytes read per single pass over the plan; weights are read once per
  expert call and reused across rows).
- `bytes_touched_quant_est_per_iter`: same with the IQ3_XXS byte estimate.
- `effective_gbps`: `bytes_touched_weights_per_iter × iters / time` (GB/s;
  1e9 B/s). This is an *effective* weight-streaming rate over the whole
  bench (includes any overheads); compare to the `bandwidth` probe's
  sequential read-sum `effective_gbps` for the same thread count.
- `effective_gflops`: `2 × params × rows × layers × experts × iters / time`
  (GFLOP/s), where params = 3,145,728 per expert.
- `checksum`: double sum of all expert outputs in canonical `(layer, expert)`
  order; a correctness/layout-invariance invariant (`scattered == bundle`).

Probe rows: `kind=bandwidth` measures sequential read-only bandwidth (sum of
floats over a buffer of `--bw-probe-mb` MiB, best of 3 reps) at each thread
count; `kind=overhead` measures the per-expert fixed overhead (tiny 3-GEMM +
activation graph, same node count as one expert call) at each thread count.

## Cost model — how to interpret it

`analyze.py` fits, per `(approach, mode, threads, layout)`, the linear model
over rows `r`:

```
T_expert(r) = w_model / (BW_eff * 1e6) + t_fixed + r * FLOPs_row / (GFLOPs_eff * 1e6)   [ms]
FLOPs_row   = 2 * 3,145,728 = 6,291,456  [FLOPs per row per expert]
```

- Measured points are `time_ms_per_expert(r)` for `r ∈ {1,2,4,8,16,32}`;
  OLS gives `intercept = w/BW_eff + t_fixed`, `slope = FLOPs_row/GFLOPs_eff`
  and `r²`.
- `t_fixed` is the per-expert fixed overhead measured by the `overhead` probe
  (`t_fixed_source=overhead_probe`); if no overhead row exists it is inferred
  from `intercept - w_actual/BW_seq` using the streaming probe
  (`bandwidth_probe`), and otherwise set to 0 (`none`).
- `BW_eff` (GB/s) = `w_actual / (intercept - t_fixed)` — effective weight
  bandwidth calibrated from the measured throughput.
- `GFLOPs_eff` = `FLOPs_row / slope` — effective per-row GEMM rate.
- `crossover_rows` = `(w_model/(BW_eff*1e6) + t_fixed) / (FLOPs_row/(GFLOPs_eff*1e6))`
  — the row count where the per-row compute term equals the memory+fixed
  term (predicted transition from memory/latency-bound to compute-bound).
- `w_model`: for `ggml`, the measured IQ3_XXS bytes (`iq3_xxs_measured`);
  for the dense proxy, the memory term is scaled to the IQ3_XXS byte estimate
  (`iq3_xxs_estimate_from_dense_proxy`) — a labeled estimate, not a
  measurement.
- `predicted` terms in `cost_model.md`: `mem_term` = `w_model/(BW_eff*1e6)`,
  `fixed_term` = `t_fixed`, `compute_term` = `r*FLOPs_row/(GFLOPs_eff*1e6)`;
  `meas/pred` compares the measured point with the model (near 1 = good fit).
  `NA` means the denominator was non-positive (e.g. `t_fixed` from a noisy
  probe exceeded the fitted intercept); widen `--iters` or re-check the run.

How to read results for the pre-hoc decision:
1. Compare `intercept_ms` / `BW_eff` across `scattered` vs `bundle` vs
   `bundle-hot` at fixed threads: that is the memory/layout effect.
2. Compare `slope_ms_per_row` / `GFLOPs_eff`: per-row compute rate (should be
   roughly layout-independent; large differences indicate noise).
3. Use `rounds_per_layer` from the bench group and the chosen `(B,K,m)` to see
   how often the greedy chooser needs multiple bundles; ties into workstream A
   (RAM duplication) and B (chooser distribution).
4. `crossover_rows` says where the expert GEMM stops being
   memory/latency-dominated on this machine/thread count; rows ≤ 32 in the
   decode regime are mostly on the fixed+memory side.
5. Only measured numbers go into the Phase-0 report; the proxy model must be
   labeled as an estimate.

## Limitations / scope

- No llama.cpp/Strata source changes; the faithful path reuses ggml's CPU
  `mul_mat` only, not the full model graph, router, scheduler, GPU/VRAM
  offload, PCIe transfers or mmap page-cache effects.
- The benchmark repeats the same `layers`-layer plan; with the default 4
  layers the working set is ~38 MiB (ggml, 8 experts × 1.2 MiB) which exceeds
  the ~30 MiB L3 of the 2012-era Xeons, but smaller than a 40-layer model
  sweep. Use `--layers 8+` for a larger working set (note: `bundle_m` should
  cover the layer sweep for `bundle-hot` contiguity; extra sectors are
  modeled as separate bundle sets).
- Dense proxy: f32 weights are 10.4× the IQ3_XXS traffic and its GEMM kernel
  is a simple C loop, not ggml's quantized kernels — only layout/address
  effects are comparable.
- Per-expert fixed overhead probe uses tiny matrices of the same op/node
  structure; it estimates dispatch/thread-sync overhead, not a real expert
  call's full fixed cost.
- The thread pool is a spin-wait pthread pool (no CPU pinning, no NUMA
  policy); no GPU is used. Results are for generic Linux on the measured
  machine only.
- `MAP_NORESERVE` requires 64-bit address space and overcommit-friendly Linux.
