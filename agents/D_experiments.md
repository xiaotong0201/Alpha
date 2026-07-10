# Agent D — Experiment Runner & Analysis

1. `scripts/run_matrix.py`: runs any cell of the 2×3 matrix from one YAML;
   3 seeds per cell; identical eval budget; logs to CSV + wandb(optional).
2. Metrics per run: efficiency curve (evals_used vs best archive train-IC and
   valid-IC), final archive size/diversity (mean pairwise mutual-IC), top-20
   elite quality, IC–diversity Pareto scatter.
3. Diagnostics: mutation_win_rate, inject_survival, buffer top-decile origin
   composition over time (GA vs policy) — these tell the story of WHO is
   feeding WHOM.
4. `scripts/backtest.py`: test-period-only; linear combiner on archive +
   top50/drop5 strategy (AlphaGen protocol) for comparability.
5. Headline figure spec: 6 efficiency curves on one axes, matched budget,
   shaded seed bands.
