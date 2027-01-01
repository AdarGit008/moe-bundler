# moe-bundler

Generic Linux llama.cpp / Strata-fork MoE router. Pre-packs overlapping, duplicated multi-layer expert bundles in RAM (v1: chosen/loaded, not streamed) to improve **aggregate decode throughput under concurrency**. Exact Qwen4 top-8 routing is preserved — no quality loss.

## V1 supported CPUs

Only these two CPU architectures are supported in V1:

| Machine | CPU | ISA |
|---|---|---|
| Machine A | Intel Core i7-3930K (Sandy Bridge-E) | AVX only (no F16C / FMA / AVX2) |
| Machine B | Intel Xeon E5-2696 v2 (Ivy Bridge-EP) | AVX + F16C (no FMA / AVX2) |

## Supported quants (standard only)

The harness is quant-agnostic (it loads whatever GGUF path you give it), but the V1 supported list is **standard quants only**:

`F16 · Q8_0 · Q6_K · Q5_K_M · Q5_K_S · Q4_K_M · Q4_K_S · Q3_K_M · Q3_K_S · Q2_K`

Q4_K_S is the V1 evaluation quant (the locked V1 baselines use it); IQ quants are deferred to V2.

## Microbench

`bench/microbench.py` — dependency-free (Python 3 stdlib). Copy `bench/template.json`, fill in the machine-specific paths (`model.path`, `model.ple`, `server.binary`), then run:

```bash
python3 bench/microbench.py <filled-template.json> [--check] [--verbose]
```

`--check` runs steps A+B only (no model file or server binary needed). `--verbose` prints llama-server command lines and step progress; per-request timings are in the final report and log tails are shown on server failure.

Steps:

- **A** `detect_arch` — CPU model, logical cores, ISA flags.
- **B** DRAM bandwidth probe — raw read bandwidth in GB/s (C probe, Python fallback).
- **C** `-t` sweep — one in-flight request at a time, median of `repeats`; the verdict is the first `-t` after which decode tg gains < 2% (memory-bound).
- **D** concurrency — n = 1/2/4; each level starts ONE `llama-server` with `--parallel n` and fires n simultaneous requests with distinct prompts (`bench.prompts`). Aggregate pp = sum of per-request prompt tok/s, aggregate tg = sum of per-request predicted tok/s; batch wall is reported separately as context only.

`result.json` is written to `bench.out_dir` (along with per-server logs).
