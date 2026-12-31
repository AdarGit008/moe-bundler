# expert-router — SSOT

Status: locked 2026-12-30. v1 scope only; implementation not started.

Repo: `adar/expert-router` (Forgejo private), local `/home/adaramir/pi_agent/projects/expert-router`,
remote `git@forgejo:adar/expert-router.git`.
Web: `http://vps-srv.tailbaf744.ts.net:3000/adar/expert-router`.

## Intent

- Outcome: general Linux llama.cpp/Strata-fork implementation of overlapping, duplicated multi-layer
  expert bundles in RAM with a user-facing RAM-budget knob (like `-ncmoe`); exact MoE routing unchanged.
- User: anyone with limited VRAM and spare host RAM running MoE models; no private/`vps-srv` tuning.
- Why now: MoE concurrency is limited by VRAM/expert working set; RAM is cheaper capacity; llama.cpp
  already does minimal per-ubatch expert grouping, so the bet is measurable gain from bundle layout.
- Success: measured aggregate decode throughput at concurrency `n` improves over the unmodified baseline
  at the same `n` on the same machine across knob settings. Linear `n*x` is aspiration, not a promise;
  report what was measured (e.g. 1.7x aggregate if that is the measured ceiling over baseline).
- Constraint: routing-independent combinatorial covering design first; v1 bundles are chosen, not loaded
  (paid in RAM occupancy); exact routing and quality preserved; claims only from measurements.
- Out of scope v1: lossy re-routing, quality loss, trace-mined bundles, JIT bundle loading, layer
  pipelining, per-machine tuning for `vps-srv`.

## Locked decisions

**Target platform**
- Any Linux; general implementation; no machine is special-cased.
- Leased for this session/workflow (until further notice): `llm2-srv` + `vps-srv`.
- Testbed facts (live via tailscale + SSH, 2026-12-30):
  - `vps-srv`: Xeon E5-2696 v2, 24 threads, 121 GiB RAM (slower RAM, double capacity),
    RTX 2080 Ti 11 GiB, `~/models/qwen4-gsq-rco/` (IQ3_XXS + Q3_K_XXS), `~/llama.cpp` at
    `333ab2e` (built). Old `fleet.yaml` entry (GTX 1070 8 GiB) is stale.
  - `llm2-srv`: i7-3930K, 12 threads, 60 GiB RAM (faster RAM, half capacity), RTX 2080 Ti 11 GiB,
    no llama.cpp yet, `~/models/qwen4-ista/` (IQ3_XXS split) + `~/models/qwen4-35b-a3b/prepared`.
- Baselines measured separately per machine; the two differ in RAM size/speed and core count.
- Implementation base: llama.cpp/Strata fork.

**Routing and model math**
- Exact Qwen4 top-8 routed experts + 1 shared expert per token per layer, with original router weights.
- No lossy re-routing, no skipped experts, no extra contributing experts; model math unchanged.
- Expert order is mathematically free (sum of 8 independent expert outputs over same layer input);
  accumulate per `(token, slot)` and sum in original slot order to avoid float-order drift.
- Tokens may use different bundle copies at each layer; a token/batch is NOT committed to one combo
  across layers.

**Bundle model (v1)**
- A bundle is a physical pack of duplicated expert copies spanning several decoder layers: per-layer
  blocks of `K` experts; bundles are distinct (`comb-i != comb-j`) and overlap (same `(layer, expert)`
  copy may appear in multiple bundles as duplicates).
- Experts are layer-local tensors: a multi-layer bundle co-locates/groups weights for several layers; it
  does not share one expert computation across layers.
- v1: all bundles resident in RAM, chosen not loaded (cost paid in RAM occupancy).
- Bundle table generation for v1: routing-independent combinatorial covering design (not trace mining).
- After v1 report: decide trace mining yes/no.

**Throughput target and measurement**
- `x` = single-request (`n=1`) decode TG (`timings.predicted_per_second`) of unmodified stock
  llama.cpp on the same machine/config.
- Test config baseline: Qwen4-35B-A3B IQ3_XXS, MTP off, fixed small context (4K), CPU+GPU mixed default;
  prefill excluded from TG.
- Measure concurrency `n` in {2, 4, 8}; aggregate decode tok/s = sum over the `n` concurrent requests.
- Pass = aggregate decode scaling at `n` is higher than the unmodified baseline at the same `n`; sweep
  the RAM-budget knob and report the measured RAM-occupancy -> throughput spectrum.
- Only measured results are claimed; linear `n*x` is the aspiration, not a gate.

**Workflow (locked order)**
1. Pre-hoc candidate design assessment (see below).
2. Start with routing-independent combinatorial covering design + implementation in a
   llama.cpp/Strata fork.
3. Test on `vps-srv` to verify coverage/gain across the RAM knob.
4. Report + recommendation.
5. Fix.
6. Decide trace mining yes/no.

## Pre-hoc assessment (before implementation, estimates only)

1. Exact combinatorial scoring (offline, no model): for candidate `B` bundles, block size `K` experts per
   layer, layer span `m`, replication `r = B*K/256`, compute RAM cost and coverage stats: per-expert
   multiplicity, distinctness, pairwise/triple co-occurrence (`lambda_t` min/mean/max), balance; use
   covering-design math / BIBD / cyclic difference sets / greedy+ILP for the RAM-vs-coverage
   Pareto curve.
2. Chooser simulation on synthetic routing (no model): generate per-layer top-8 sets for `n` tokens under
   uniform, Zipf-skewed, and clustered priors; evaluate expectation and adversarial worst case; measure
   bundles touched/rounds, working-set bytes, bundle switches, hot-bundle read fraction, rows-per-expert
   distribution, and coverage metrics.
3. Microbenchmark + cost model on generic Linux (`vps-srv`): Qwen4-sized expert GEMMs (`mul_mat_id` or
   equivalent, 2048->512, IQ3_XXS) with 1..n rows; compare single scattered copy vs duplicated contiguous
   multi-layer bundles; calibrate a simple bytes/bandwidth + GEMM/thread-overhead model from measured `x`
   and pick 2-3 candidate designs/knobs for the real implementation test.

Pre-hoc limits: it cannot settle llama.cpp graph/server integration overhead, real user routing
distributions, or real cache/GPU effects; only the implemented test can.

## V1 runtime model

- Model router in `llm_graph_context::build_moe_ffn` (`src/llama-graph.cpp`) computes logits over 256 ->
  softmax -> exact top-8 ids + weights per token; shared expert added separately.
- `ggml_compute_forward_mul_mat_id` groups all `(token, slot)` rows by expert id per ubatch and layer,
  skips zero-count experts, runs each selected expert matrix once over its rows. This is minimal exact
  work within one ubatch/layer; it does not dedup across ubatches/steps and tiny row counts are
  latency-bound.
- Router/scheduler per layer: pending = all `(token, slot, expert_id, weight)` pairs for active tokens;
  choose bundle(s) covering pending exact experts (greedy coverage and variants to be tested), batch rows
  per expert from the chosen bundle copies, write per-slot outputs, remove pending pairs, repeat until
  all exact top-8 experts are computed; sum slots in original order; proceed to next layer.
- RAM-budget knob analogous to `-ncmoe` controls the number/size of resident bundles (user picks point on
  the RAM-vs-throughput spectrum).

## Open items (to settle by pre-hoc and/or measurement)

- Design parameters: `K`, `B`, layers per bundle `m`, coverage target `t`/`lambda`, replication `r`.
- Exact fork base/branch layout in this repo (llama.cpp at `333ab2e` vs Strata fork).
- Knob name and CLI/API surface; default sweep grid.
- Test prompt set and fixed decode workload; exact baseline launch flags on `vps-srv`.
- Pre-hoc simulation distributions and microbenchmark harness details.

## Qwen4 reference facts (research)

- Qwen4-35B-A3B, Apache-2.0: ~35B main params, ~3.8B active/token, ~20.5B PLE n-gram embedding, ~2B MTP
  (~56B total); 40 layers = 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention), MoE on all layers.
- MoE: 256 routed experts, 8 routed + 1 shared per token, hidden 2048, expert intermediate 512; router
  softmax over 256 -> top-8 -> renormalize; shared expert added with sigmoid gate. In GGUF/llama.cpp the
  experts are three separate per-layer tensors: `ffn_gate_exps.weight`/`ffn_up_exps.weight` [2048,512,256]
  and `ffn_down_exps.weight` [512,2048,256] (last dim = 256 experts); router `ffn_gate_inp.weight`
  [2048,256], shared `ffn_{gate,up,down}_shexp.weight`. ~3.15M params/expert.
- Other: 4 gated residual streams; PLE table at layer 2 (16 lookups/token, 10M n-gram vocab);
  1,048,576 native context; QSA indexer budget 512 blocks/2048 tokens; MTP 1 layer; ViT 27 layers.
- Runs: Transformers, vLLM, SGLang, TokenSpeed; local llama.cpp GGUF, ollama, Unsloth, MLX, LiteRT-LM.
  Vendor H200 BF16+MTP reference: vLLM ~330 tok/s single, ~2,660 output tok/s at 64 concurrent;
  SGLang ~260 tok/s single, ~2,180 output tok/s at 64 concurrent.
- Sources: https://huggingface.co/Qwen/Qwen4-35B-A3B ;
  https://huggingface.co/blog/qwen4 ;
  https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json ;
  https://github.com/huggingface/transformers/tree/v5.27.0/src/transformers/models/qwen4_moe ;
  https://unsloth.ai/docs/models/qwen4 ;
  https://github.com/QwenLM/qwen4 ;
  local: `~/pi_agent/projects/pi_it-wt/x79-envelope/machines/llm3-srv/setup.md`.
- Local code facts (verified recon 2026-12-31):
  - `vps-srv` `~/llama.cpp` @ `333ab2e` built with `GGML_CUDA=ON` but `CMAKE_CUDA_ARCHITECTURES=61`
    (sm_61 cubin+PTX; GPU is now 2080 Ti sm_75 -> runs via PTX JIT, untested). `src/llama-graph.cpp`
    (`build_moe_ffn`), `ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_compute_forward_mul_mat_id`),
    `src/llama-moe-cache.h`.
  - `llm2-srv` `~/src/llama.cpp` (shallow @ `4697453`, arch 75, gcc-13) + `~/src/Strata`; `333ab2e` not
    in its clone (fresh fetch needed).
  - llama.cpp already exposes RAM-knobs: `-ncmoe/--n-cpu-moe N` (keep first N layers' MoE in CPU RAM) and
    `--moe-cache-mib`. Our bundle knob is additive/orthogonal, not a rename.
- GGUF expert facts (parsed from shard 1, both machines): `qwen4exp`, `block_count=41` (40 main + blk.40
  MTP), `expert_count=256`, `expert_used_count=8`, hidden 2048, expert FF 512. Quant is per-layer MIXED
  ("IQ3_XXS" is only a size label): IQ3_S 60.6% / IQ2_S 15.1% / IQ3_XXS 8.2% / IQ2_XXS / IQ2_XS / IQ1_M /
  Q4_K(blk.40) of expert bytes. Expert bytes total 11.70 GiB (11.28 GiB over 40 main layers),
  avg 1,182,515 B/expert (~1.13 MiB), 178-330 MiB/layer; blk.0 = 991,232 B/expert.
