# Phase 0 — Pre-hoc analysis (approval draft)

Status: proposed 2026-12-30 — awaiting approval. No implementation work starts until approved.
Parent SSOT: `../SSOT.md`; locked decisions live there only.

## Goal

Quantitatively assess routing-independent overlapping multi-layer expert-bundle designs and chooser
policies before changing llama.cpp/Strata, and shortlist 2-3 candidate designs/knobs for the Phase 1
measured test. Everything here is a pre-hoc estimate, never an achievement claim.

## Fixed inputs (from SSOT)

- Model vector: Qwen4-35B-A3B, 40 MoE layers, 256 routed experts/layer, top-8 + 1 shared, hidden 2048,
  expert intermediate 512; experts are layer-local tensors.
- v1 bundle model: physical packs of duplicated expert copies spanning several layers; bundles are
  distinct and overlap; per-layer exact routing unchanged; bundles chosen and resident in RAM, not
  loaded.
- Reference test config: IQ3_XXS, MTP off, fixed small context (4K), prefill excluded from TG.
- Testbed for measurements: `vps-srv` (generic Linux: Xeon E5-2696 v2 24 threads, 121 GiB RAM,
  GTX 1070 8 GiB), with its existing `~/models/qwen4-gsq-rco/` and `~/llama.cpp` at `333ab2e`.
- User knob: RAM budget vs resident bundle count/size, analogous to `-ncmoe`.

## Workstream A — Combinatorial design generator + analyzer

- Generate routing-independent block families over 256 experts per layer:
  - cyclic / BIBD-style constructions, greedy pair/triple covering; ILP/CP-SAT only if available.
  - parameters: block size `K` experts/layer, bundles `B`, layer span `m`, replication
    `r = B*K/256`, coverage target `t`/`lambda`.
- Score exactly: coverage of every `(layer, expert)`, per-expert multiplicity min/mean/max, pairwise and
  triple co-occurrence `lambda_t`, balance, distinctness, RAM duplication factor and bytes for the
  reference expert size, knob sweep curve.
- Output: `reports/phase0-designs.md` with a RAM-factor vs coverage/overlap Pareto table and 3-6
  shortlisted `(K, B, m, construction)` candidates spanning the RAM spectrum.

## Workstream B — Chooser simulator

- Simulate a per-layer active batch of `n` tokens (`n` in 1, 2, 4, 8, 16; enough trials) with exact
  top-8 draws from synthetic priors:
  - uniform random without replacement;
  - Zipf-skewed expert popularity;
  - clustered/correlated expert sets (plus an adversarial worst case).
- Chooser policies: greedy max-coverage (count and router-weight variants), baseline flat grouping over
  the union (current `mul_mat_id` semantics).
- Metrics: bundles touched per layer, rounds/bundle switches, working-set bytes, hot-bundle read
  fraction, rows-per-expert distribution, expected and worst-case behavior, sensitivity to priors.
- Output: `reports/phase0-sim.md` plus shortlisted chooser-policy/design pairs.

## Workstream C — Hardware microbenchmark + cost model

- Standalone harness (not a llama.cpp patch) for Qwen4-sized expert GEMMs (2048->512, 3 matrices per
  expert, IQ3_XXS or equivalent ggml quant): rows `1..n`; memory layouts: single scattered copy vs
  duplicated contiguous multi-layer bundle, plus hot-bundle cache case.
- Measure on `vps-srv` (generic Linux): throughput, memory bandwidth, thread behavior. Also measure the
  stock baseline single-request `x` (and optional `n` concurrency curve) for the reference test config,
  or explicitly defer the baseline curve to Phase 1 if the user prefers.
- Calibrate a simple cost model (bytes/bandwidth + GEMM/thread overhead from measured `x`) and produce
  predicted ceilings/sweet spots.
- Output: harness code + `reports/phase0-microbench.md` with measurements and limits.

## Deliverables and exit criteria

- Single pre-hoc report `reports/phase0-prehoc.md`: method, measurements, tables, limitations,
  recommended 2-3 candidate designs/knobs for Phase 1, go/no-go and risks.
- Scripts runnable on generic Linux; no llama.cpp/Strata source changes; no trace mining.
- Every number tied to a reproducible command/measurement or explicitly labeled estimate.
- Phase 1 starts only after this report is accepted.

## Proposed repo layout

- `docs/SSOT.md` — locked decisions (single source of truth).
- `docs/phases/phase-0-pre-hoc.md` — this plan.
- `prehoc/` — design generator, chooser simulator, report/data generation scripts (code, committed).
- `microbench/` — standalone expert GEMM/layout harness (code, committed).
- `reports/` — generated reports/data (prose/output; uncommitted unless explicitly asked).

## Out of scope (Phase 0)

- Modifying llama.cpp/Strata source, integrating the bundle loader/chooser, kernel tuning.
- Trace mining from real model routing, lossy routing, quality evaluation, JIT loading, layer pipelining.
- Final speedup claims (only Phase 1 measured test can produce those).
