# Agent D — Experiment Matrix & Analysis          (branch: `exp`)

## Deliverables

1. `scripts/run_matrix.py` — one YAML → one cell of the matrix
   {random, sil, gfn, qfr, llm} × {bare, +engine}, N seeds.
   - "bare" = learner-only loop (propose → evaluate → observe), same
     `Evaluator` instance so `n_evals` accounting is identical.
   - Hard budget stop: run ends when `Evaluator.n_evals >= budget`, not at a
     generation count. All cells share the budget.
   - Emits per-run: efficiency curve CSV (n_evals vs best archive IC),
     final archive (exprs + train/valid IC + pairwise-corr matrix),
     GenLog dump (mut_beats_parent, injected-survival, buffer quantiles).
2. `scripts/aggregate.py` — mean±std curves across seeds; Pareto plot
   (archive mean-IC vs archive diversity); the 2×N summary table.
3. `scripts/backtest.py` — the ONLY file allowed to touch TEST split:
   linear combination of archive on valid → IC/RankIC/ICIR + top-drop
   long-short AR/SR/MDD on test. Runs once per finished matrix.
4. `experiments/crossover_dividend.py` on real data (flag `--data csi300`)
   — the decision-grade dividend verdict (synthetic verdict is already in
   README; it validates mechanics, not markets).

## Diagnostics to plot (paper figures)

- efficiency curves per cell (the headline figure);
- mutation efficacy (`mut_beats_parent`) vs generation, split by
  policy-guided vs random mutation origin;
- injected-individual survival rate vs generation;
- archive diversity vs generation.

## Acceptance

- `python scripts/run_matrix.py --cell sil+engine --budget 30000 --data
  synthetic --seeds 3` end-to-end < 30 min CPU; all artifacts written under
  `runs/<cell>/<seed>/`.
- Deterministic given seed (assert two runs produce identical curves).
