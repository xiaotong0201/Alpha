# EvoAlpha

A **learner-agnostic Evolutionary-RL harness** for formulaic alpha mining.

Research claim under test: a population shell — GA production (same-depth
crossover + mutation), shared replay buffer, learner injection, and
**policy-as-mutation** (the learner conditionally completes truncated
subtrees) — improves *any* sequence generator (REINFORCE / QFR / GFlowNet /
frozen LLM) at matched evaluation budget.

Lineage: AutoAlpha (hierarchical GA, root genes) · AlphaGen (RL over alpha
sets) · QFR (variance-bounded REINFORCE) · AlphaSAGE (GFlowNets, dense
rewards) · ERL (Khadka & Tumer, 2018).

## Quick start

```bash
pip install -e ".[dev]"          # numpy + pandas + pytest
pytest                            # 133 tests
python experiments/run_ga_synthetic.py       # pipeline smoke + efficiency CSV
python experiments/crossover_dividend.py     # core-hypothesis falsification
```

No market data, torch, or qlib needed for the skeleton: `data/synthetic.py`
plants a known compositional signal and reports its oracle IC as the ceiling.

## Verified so far (synthetic panel, oracle |IC| ≈ 0.31)

- Pure-GA harness recovers the planted component `csrank(ts_delta($close,5))`
  (|IC| ≈ 0.26) within ~3k unique evaluations.
- Crossover-dividend experiment: children of elite×elite crossover reach
  ~21× the median |IC| of from-scratch expressions, while random×random
  crossover ≈ scratch — i.e. the dividend comes from **elite genes**, not
  from the operator mechanics. (Pipeline validation; the decision-grade run
  is on CSI300.)
- Random mutation beats its parent ~0–4% of the time — the diagnostic that
  motivates policy-as-mutation.

## Architecture in one paragraph

`engine.Engine` runs generations: tournament-selected parents undergo
same-depth crossover; children mutate, where mutation punches a `Hole` into
the tree and asks the learner to `complete()` it with probability p(t)
(linear ramp), else regrows randomly. Every evaluated expression enters a
shared `ReplayBuffer` as a `Trajectory`; the learner `observe()`s each
generation and `propose()`s candidates that are injected into the population
under parent-offspring replacement (the ERL "fuse": a collapsed learner's
proposals die against a diverse population). Elites pass |IC| + mutual-corr
gates into an `Archive`, which in turn defines the novelty term of the
composite reward — so the reward landscape shifts as discovery progresses,
which is exactly the non-stationarity population methods tolerate well.

## Layout

See `CLAUDE.md` (orchestration guide + subagent task decomposition) and
`docs/agents/` (per-agent task cards). Frozen plug-in contract:
`evoalpha/learners/base.py`.

## Status

Phase 0 (this repo): skeleton + tests + falsification tooling — done.
Phase 1: qlib/CSI300 adapter, four learner plugins, matched-budget matrix,
AlphaSAGE reproduction gate. See CLAUDE.md "Definition of done".
