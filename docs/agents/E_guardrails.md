# Agent E — Guardrails & Baseline Reproduction    (branch: `guard`, START FIRST)

Runs in parallel with A/B from day one; nothing else is trusted until E1
lands.

## E1 — AlphaSAGE reproduction (decision gate)

Reproduce AlphaSAGE on CSI300 from its own repo/protocol. Target: reported
IC ≈ 0.079 / SR ≈ 1.71 within reasonable tolerance (document your tolerance
and any protocol deviations). If it does NOT reproduce, STOP the comparison
work and recalibrate what "AlphaSAGE baseline" means for this project —
comparing against a number nobody can reproduce is worthless.
Deliverable: `docs/alphasage_repro.md` with configs, seeds, results.

## E2 — Leakage tests (`tests/test_leakage.py`)

- Reward path only ever receives the TRAIN panel: patch `Evaluator` to
  fingerprint its `y`, assert engine/learners never see valid/test arrays.
- Archive admission may use VALIDATION but never TEST.
- Grep-level CI check: no file outside `scripts/backtest.py` imports the test
  split accessor.

## E3 — Budget-accounting tests (`tests/test_budget.py`)

- `Evaluator.n_evals` increments once per unique expression, cache hits don't
  count, both bare and +engine paths meter through the same instance.
- A matrix cell stops within one generation of budget exhaustion.

## E4 — Statistical hygiene

- `scripts/deflate.py`: given the total number of unique expressions
  evaluated in a run, report deflated Sharpe / a simple multiple-testing
  haircut for the final backtest numbers (cite Bailey & López de Prado).
- Enforce in `aggregate.py`: every table cell reports n_seeds and std, never
  a single-seed point estimate.

## Acceptance

- All new tests green and wired into `pytest` default run.
- E1 report merged before any D-produced comparison figure is treated as a
  result.
