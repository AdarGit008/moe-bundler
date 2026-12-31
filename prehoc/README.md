# prehoc — Phase-0 pre-hoc analysis (workstreams A & B)

Pure Python 3 stdlib package; no third-party dependencies. Everything is an
offline estimate/model, not a throughput measurement. See `docs/SSOT.md` and
`docs/phases/phase-0-pre-hoc.md` for locked decisions and scope.

## Generate all artifacts

```bash
python3 -m prehoc.run_phase0            # 500 trials per (prior, n) cell, ~40 s CPU
python3 -m prehoc.run_phase0 --skip-sim # workstream A only (~20 s CPU)
```

Writes:

- `prehoc/designs.json` — 240-entry design sweep (K, B, m, construction) with
  exact coverage/multiplicity/lambda_2/lambda_3/balance/distinctness/RAM metrics
  (`shortlisted` / `pareto_frontier` flags mark the selected families).
- `reports/phase0-designs.md` — workstream A report + RAM-vs-coverage Pareto table.
- `prehoc/sim_results.json` — machine-readable chooser simulation results.
- `reports/phase0-sim.md` — workstream B report + shortlisted policy/design pairs.

## Run tests

```bash
python3 -m unittest discover -s prehoc/tests -t .
```

## Layout

- `constants.py` — locked Qwen4 reference numbers; `DEFAULT_EXPERT_BYTES` is an
  IQ3_XXS estimate (1,204,480 B/expert) until GGUF metadata confirms it.
- `designs.py` — constructions (`cyclic`, `greedy_pair`, `greedy_triple`, `random`),
  exact analyzer, sweep, Pareto frontier, shortlist.
- `sim.py` — priors (`uniform`, `zipf`, `clustered`, `adversarial`), chooser policies
  (`flat`, `greedy_count`, `greedy_weight`), per-layer metrics and simulation driver.
- `run_phase0.py` — report/data generation entry point.
- `tests/` — stdlib unittest suite.
