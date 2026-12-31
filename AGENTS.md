# AGENTS.md — moe-bundler

Generic Linux llama.cpp / Strata-fork MoE expert-bundle router. Pre-packs overlapping,
duplicated multi-layer expert bundles in RAM to raise **aggregate decode throughput under
concurrency**, preserving exact Qwen4 top-8 routing (no quality loss).

## 1. How we work (≤20 atomic rules)

1. The user directs; the agent orchestrates — dispatch flash agents in parallel (one head per machine), never implement directly.
2. Coders build; the orchestrator verifies, stamps, and PRs — nothing ships unverified.
3. Only measured results are claimed; pre-hoc numbers are estimates, never achievements.
4. Nothing runs on a leased machine without an explicit orchestrator mandate.
5. No destructive actions without prior approval.
6. Update the user at the end of every step/phase with concrete numbers.
7. Phase-gate the work: pre-hoc analysis lands before any implementation (Phase 0 → 1).
8. Lock decisions after measurement, never on prediction.
9. Generic Linux code only — the two testbeds are hardware samples, not the product.
10. Exact routing only: no skipped/extra experts; sum per-slot outputs in router order to avoid float drift.
11. Intent lives in code (docstrings/comments); no spec/prose files.
12. Reports and prose stay uncommitted (gitignored); code is committed.
13. Serialize shared-rig workstreams — one measurement at a time, load guard < 0.5.
14. Fair baseline = best unmodified config within the V1 quant, per machine.
15. Cold-read every doc with a fresh subagent before finalizing.
16. The bench harness is stdlib-only Python with a JSON template (no pip deps, no YAML).
17. Concurrency = `--parallel N` + N simultaneous requests, never N processes or serial requests.
18. Concurrency tests send N distinct prompts (not N copies) so requests select different experts.
19. Keep the RAM-budget knob (like `-ncmoe`) as the user-facing control for resident bundles.

## 2. Orientation — building for a stranger, not for us

- This ships to arbitrary Linux users of llama.cpp/Strata-fork; our rigs are only testbeds.
- No hardcoded paths, hostnames, accounts, tokens, tailnet/Forgejo addresses, or machine-specific flags in code.
- Machine-specific facts (model paths, ngram shards, `-t`, ports) belong in the user-filled template, not in code.
- Assume a fresh machine: only the documented V1 CPU archs + standard quants + llama.cpp commit; everything else is self-detected.
- If a decision only helps our machines, it is private-case code and wrong.
- Never leak our operational context (leases, accounts, internal names) into deliverables, docs, or commits.
- The "user" is a stranger who reads the README and runs the harness cold — optimise for that, not our workflow.

## 3. Operations & logistics

- Repo: GitHub `AdarGit008/moe-bundler` (canonical, public); Forgejo `adar/moe-bundler` is a read-only pull mirror.
- Local checkout: `~/pi_agent/projects/moe-bundler`; branches `main` (stable) + `phase-0` (active dev).
- Testbeds (leased until further notice):
  - `llm2-srv` — i7-3930K, AVX only (no F16C/FMA/AVX2), 6C/12T, 60 GiB, RTX 2080 Ti 11 GiB.
  - `vps-srv` — Xeon E5-2696 v2, AVX+F16C, 12C/24T, 121 GiB, RTX 2080 Ti 11 GiB.
- llama.cpp pinned at commit `333ab2e`, built for sm_75; `-lm none` is the no-mmap flag (`--no-mmap` does not exist).
- Model: Qwen4-35B-A3B Q4_K_S (2 GGUF shards) + ngram Q8_0 via `--ple`.
- Server flags: `-c 4096 -ngl 99 -ncmoe 22 -fa on -lm none`; prompt "The quick brown fox jumps over the lazy dog.", `n_predict=128`, `temperature=0`, median-of-3.
- V1 quants (standard only): `F16 · Q8_0 · Q6_K · Q5_K_M · Q5_K_S · Q4_K_M · Q4_K_S · Q3_K_M · Q3_K_S · Q2_K`; IQ quants deferred to V2.
- V1 concurrency: `n = 1/2/4` (n=8 dropped — CUDA OOM on 11 GiB GPUs).
- Locked baselines (Q4_K_S): llm2 41.39 tok/s @ `-t 12`; vps 33.52 tok/s @ `-t 12`; DRAM BW llm2 39.21 / vps 19.53 GB/s.
- Prose docs: `README.md` + `docs/knowledge.md` (+ this file); `reports/` and `docs/orchestration.md` are gitignored.
