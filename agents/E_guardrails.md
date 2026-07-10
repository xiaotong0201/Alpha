# Agent E — Guardrails & Baseline Reproduction (START FIRST)

1. **Reproduce AlphaSAGE on CSI300** from its repo with its own protocol.
   Report IC/ICIR/RIC/SR vs paper values (0.079/0.496/0.094/1.71). If off by
   >20%, document every protocol difference found (universe filters, costs,
   combiner) in docs/repro_report.md — the whole project's baseline depends
   on this.
2. tests/test_leakage.py: static+runtime checks that reward computation never
   touches valid/test tensors (tag data splits, assert on access).
3. tests/test_budget.py: bare and shell runs at equal budget report equal
   evals_used; no evaluation bypasses `shell._evaluate`.
4. Multiple-testing note: implement deflated Sharpe for the final backtest
   report (Bailey & López de Prado) as a reporting extra.
