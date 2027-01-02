# Expert-Router — Session Knowledge (persistent)

Read this before re-benchmarking or re-investigating baselines, so we never repeat this session.
Last updated: 2027-01-01.

## 1. What we did
- Two leased testbeds: **Machine A** (i7-3930K, 6C/12T, AVX only) and **Machine B** (Xeon E5-2696 v2, 12C/24T, AVX+F16C). Neither has AVX2/FMA. Each has RTX 2080 Ti 11 GiB. Rebuilt llama.cpp @ `333ab2e` for sm_75 on both.
- Measured single-request decode `x = timings.predicted_per_second` (median of 3 × 128-token completions, temp 0, cache_prompt off) for Qwen4-35B-A3B (MoE 256 experts, top-8) across thread counts and two quants.
- Investigated why Machine A decoded slower than Machine B.

## 2. What was done (results)
Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, two builds + shared ngram Q8_0 (via `--ple`):
- **IQ3_XXS** (3.25 bpw, main shard 15.54 GB) — expert tensors IQ3_S/IQ2_*, expensive codebook dequant.
- **Q4_K_S** (4.50 bpw, main shard 20.92 GB = **+35% bytes**) — expert tensors IQ4_XS + Q4_K, cheap dequant.

x (tok/s), median-of-3:

| machine | quant | -t1 | -t6 | -t12 | -t16 | -t24 |
|---|---|---|---|---|---|---|
| Machine A | IQ3_XXS | 7.8 | 28.4 | 29.7 | — | — |
| Machine A | Q4_K_S | 13.8 | 38.6 | **41.4** | — | — |
| Machine B | IQ3_XXS | 7.6 | — | 36.3 | — | 37.6 |
| Machine B | Q4_K_S | 13.1 | 32.3 | **33.5** | 32.7 | 31.8 |

**Locked V1 baselines (Q4_K_S): Machine A 41.4 @ -t12 · Machine B 33.5 @ -t12.**
DRAM read BW (measured): Machine A ~39 GB/s · Machine B ~19 GB/s.
Flags: `-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none --parallel 1`.

## 3. What was expected
- Machine B > Machine A purely on hardware (more cores + F16C).
- A "no-F16C" compile flag would speed up Machine A.
- Higher-bit quant = more bytes = slower everywhere.

## 4. The gap
- **F16C was irrelevant**: FP32/llamafile-off rebuild → no change; KV dtype (`q8_0`/`f32`) → no change.
- **Quant flips the ranking**: Q4_K_S vs IQ3_XXS = **+39% on Machine A (@ -t12)** but **−8% (@ -t12) / −15% (@ -t24) on Machine B**.
- **On Machine B the winner depends on threads**: Q4 wins at -t1 (13.1 vs 7.6), IQ wins at -t12/-t24 (36.3/37.6 vs 33.5/31.8). A single-machine data-vs-compute crossover.

## 5. Why the gap (root causes)
- **F16C is a red herring.** FP16→FP32 uses a 256 KB lookup table even on F16C CPUs (PR #30343, present in our commit); IQ quants dequantize in the integer domain. There is no "skip F16" flag.
- **Machine A's real limit = AVX-only (no AVX2/FMA) on the IQ codebook dequant.** Proof: at -t1, x is nearly tied (7.8 vs 7.6) despite Machine A having 2× DRAM BW → per-core *compute-bound*, not bandwidth-bound.
- **Q4_K_S experts (IQ4_XS + Q4_K) dequantize cheaply** → compute-bound Machine A frees up (+39%); bandwidth-bound Machine B pays for +35% bytes (−8 to −15%).
- The machines sit on **opposite sides of the data-vs-compute crossover**; on Machine B, thread count moves the crossover point.

## 6. Lessons
1. **Dequant kernel cost** — not AVX2/F16C flags — dominates quantized MoE decode on these CPUs.
2. **Quant choice is machine- AND thread-dependent** (it sets the crossover). "More bits = slower" is false when compute-bound.
3. **Fair baseline = best unmodified config per machine**, within the V1 quant.
4. The router's premise (reuse pre-packed expert bytes) pays off only when **bandwidth-bound** → V1 evaluates on Q4 (data-heavy), not IQ (compute-heavy).
5. **Cleanliness:** one measurement at a time per machine; a stray `sha256sum` contaminated an early sweep.

## 7. Decisions locked (V1)
- **Both machines use Q4_K_S.** IQ quants deferred to V2.
- Note: Machine B's *fastest* unmodified config is IQ3_XXS (37.6 @ -t24), but Q4 is chosen **deliberately** (not for speed) to put the workload in the bandwidth-bound regime where the router's thesis applies.
- Metric `x` = single-request predicted_per_second; success = aggregate TG (n concurrent) beats same-`n` unmodified baseline; linear `n·x` is aspiration only. The n>1 harness is step D of `bench/microbench.py`: one `llama-server` started with `--parallel N` and N simultaneous requests carrying N distinct prompts (`bench.prompts`), concurrency levels n = 1/2/4, median of 3; aggregate TG = sum of per-request `predicted_per_second`, aggregate PP = sum of per-request `prompt_per_second`, batch wall time is context only.

## 8. Measured baselines (unmodified Q4_K_S, -t 12, median of 3)
Aggregate TG (tok/s), n simultaneous requests, one server per level at `--parallel n`:

| machine | DRAM read | n=1 | n=2 | n=4 |
|---|---|---|---|---|
| Machine A (i7-3930K) | 38.95 GB/s @ T=12 | 41.88 | 53.09 (1.27×) | 63.32 (1.51×) |
| Machine B (Xeon E5-2696 v2) | 19.52 GB/s @ T=8 | 33.66 | 44.48 (1.32×) | 55.40 (1.65×) |

- Aggregate PP (context): Machine A 64.06 / 83.74 / 101.33 · Machine B 66.23 / 76.42 / 97.77 at n=1/2/4; batch wall is context only.
- Q4_K_S expert bytes measured from GGUF metadata = **1,654,784 B/expert** (mean per-layer expert bytes 423,624,704 B × 40 main layers = 16,944,988,160 B = 15.78 GiB), replacing the earlier estimate.
- Same-`n` aggregate-TG targets to beat: 53.09 / 63.32 on Machine A and 44.48 / 55.40 on Machine B at n=2 / 4.
