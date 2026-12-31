# expert-router

Generic Linux llama.cpp / Strata-fork MoE router. Pre-packs overlapping, duplicated multi-layer expert bundles in RAM (v1: chosen/loaded, not streamed) to improve **aggregate decode throughput under concurrency**. Exact Qwen4 top-8 routing is preserved — no quality loss.

## V1 supported CPUs

Only these two architectures are supported in V1:

| machine | CPU | ISA |
|---|---|---|
| `llm2-srv` | Intel Core i7-3930K (Sandy Bridge-E) | AVX only (no F16C / FMA / AVX2) |
| `vps-srv` | Intel Xeon E5-2696 v2 (Ivy Bridge-EP) | AVX + F16C (no FMA / AVX2) |

## Supported quants (standard only)

The harness is quant-agnostic (it loads whatever GGUF path you give it), but the V1 supported list is **standard quants only**:

`F16 · Q8_0 · Q6_K · Q5_K_M · Q5_K_S · Q4_K_M · Q4_K_S · Q3_K_M · Q3_K_S · Q2_K`

## Microbench

`bench/microbench.py` — dependency-free (Python 3 stdlib). Fill `bench/template.json`, then:

```bash
python3 bench/microbench.py bench/template.json
```

It (1) detects CPU arch, (2) probes raw DRAM read bandwidth, (3) sweeps `-t` to find where **one request becomes memory-bound**, and (4) measures **n = 1/2/4 concurrent requests** (via `--parallel n` + n simultaneous completions) and reports aggregate `pp` (prefill tok/s) and `tg` (decode tok/s).
