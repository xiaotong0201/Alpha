# EvoAlpha — Claude Code Orchestration Guide

## Project goal

Test one claim: **an evolutionary shell (population + shared replay buffer +
policy injection + policy-as-mutation) improves ANY sequence generator for
formulaic alpha mining.** Experiment matrix: {REINFORCE-SIL, QFR, GFlowNet,
frozen-LLM-mutator} × {bare, +shell}, on CSI300, under a HARD shared
evaluation budget.

## Current state (verified — do not rebuild)

A self-contained, dependency-light (numpy+pandas only) skeleton is DONE and
tested (133 tests green):

```
evoalpha/
  expr/ops.py           operator registry (T,N)-panel ops, NaN-safe
  expr/ast.py           Expr trees: evaluate / RPN roundtrip / subtree surgery
                        (punch_hole -> Hole -> complete = policy-as-mutation)
  eval/metrics.py       backtest-free metrics: IC, RankIC, ICIR, stability,
                        mutual_corr, cheap signatures for dedup
  eval/reward.py        Evaluator (LRU cache + budget meter) and
                        CompositeReward = |IC| + lam1(t)*novelty + lam2(t)*stab
  population/genetic.py same-depth crossover; mutate(completer=...) hook
  population/population.py  parent-offspring replacement; Archive with
                        |IC| + mutual-corr admission gates (AlphaSAGE novelty)
  learners/base.py      *** the frozen plug-in contract ***
                        Learner = observe / propose / complete
                        + ReplayBuffer + RandomLearner (pure-GA baseline)
  engine.py             ERL generation loop; per-gen GenLog diagnostics incl.
                        mut_beats_parent (mutation-efficacy) and budget meter
  data/synthetic.py     panel with a planted compositional signal + oracle IC
experiments/
  run_ga_synthetic.py   smoke + efficiency-curve CSV
  crossover_dividend.py the E/R/S falsification experiment (see below)
tests/                  133 passing; treat as regression gate
docs/agents/            per-agent task cards (A..E)
```

Verified on synthetic data: the harness recovers the planted formula
csrank(ts_delta($close,5)); crossover-dividend experiment shows
med|IC|(elite x elite) / med|IC|(scratch) ~ 21x while random x random ~ 1x
(dividend comes from elite genes, not operator mechanics). This validates the
PIPELINE; the decision-grade dividend verdict requires real data.

## Ground rules (apply to every agent)

1. **The plug-in contract is frozen.** `evoalpha/learners/base.py` defines
   `Learner` (observe / propose / complete) and `Trajectory`. Do not change
   signatures without updating ALL implementations and `engine.py` in one PR.
2. **Reuse, don't rewrite.** For the real-data phase, vendor code under
   `vendor/` — fork AlphaGen (github.com/RL-MLDM/alphagen) for its qlib data
   pipeline; port AlphaSAGE's TB loss + RGCN encoder for the GFlowNet learner.
   Wrap vendored code behind our interfaces; never modify it in place.
3. **Data discipline.** Reward sees TRAIN-period stats only. Archive admission
   may additionally use VALIDATION. TEST is touched exactly once, in
   `scripts/backtest.py`. Leakage tests (Agent E) must fail any violating path.
4. **Budget accounting.** `Evaluator.n_evals` counts unique expressions and is
   the ONLY budget meter. Bare-learner runs must use the same Evaluator. All
   comparisons at matched budget.
5. **Determinism.** Everything seeds from config; `test_seeded_determinism`
   must stay green.
6. Each agent works on its own branch; the integration agent merges.

## Subagent decomposition

Start E immediately (critical path); A and B in parallel with it; C1–C3 after
B lands (parallel; they share B's masking/parsing utilities); D last.
Authoritative task cards live in `docs/agents/A_infra.md` … `E_guardrails.md`
and are written against the CURRENT layout in "Current state" above.

| Agent | Branch | Deliverable |
|---|---|---|
| A – Data | infra | qlib CSI300 adapter producing (X:(T,N,F), y:(T,N)) + feature_names, same shape contract as data/synthetic.py; cached to disk |
| B – Learner: Self-Imitation | gen-sil | `SelfImitationLearner`: reward-weighted BC on buffer top-quantile + small on-policy REINFORCE; torch; RPN sequence model with prefix-conditioned `complete()` |
| C1 – Learner: GFlowNet | gen-gfn | `GFlowNetLearner`: trajectory-balance (off-policy native — feed GA trajectories directly); RGCN or Transformer encoder; this is the AlphaSAGE-comparable cell |
| C2 – Learner: QFR | gen-qfr | `QFRLearner`: variance-bounded REINFORCE baseline per the QFR paper |
| C3 – Learner: LLM mutator | gen-llm | `LLMMutatorLearner`: frozen LLM, in-context parents+scores, no observe(); the DeepMind-AlphaEvolve-style axis |
| D – Experiments | exp | matrix runner (learner x {bare, +shell}) at matched budget; efficiency curves; diversity/Pareto plots; crossover_dividend on CSI300 |
| E – Guardrails | guard | leakage tests, budget tests, AlphaSAGE reproduction on CSI300 (IC 0.079 / SR 1.71 tolerance check) — **critical path: start immediately** |

## Critical path

Agent E's AlphaSAGE reproduction comes first: if the published numbers don't
reproduce within tolerance, stop and recalibrate before any comparison work.
Second gate: Agent D reruns `experiments/crossover_dividend.py` on CSI300 —
if the dividend is absent on real data, escalate before building more learners.

## Known TODOs / sharp edges

- `Archive.diversity()` is O(n^2) full-matrix mutual-corr; stats() skips it
  for n>40. Replace with signature-based approximation if it bottlenecks.
- Population dedup is signature-corr based (dup_thresh=0.95); AutoAlpha's
  PCA-similarity is a candidate upgrade (cheap win, Agent B').
- `ops.py` op set is minimal-but-sane; extending it changes the search space —
  freeze it before the matrix experiments and record the set in run configs.
- Reward IC is |IC| everywhere (sign-free); portfolio code must re-derive sign.
- No transaction-cost / turnover term in the reward yet (phase-2 item).

## Definition of done (phase 1)

- `pytest` green, including new leakage and budget tests.
- `python scripts/run_matrix.py --cell gfn+shell --budget 50000` runs end to
  end on CSI300 and writes an efficiency-curve CSV.
- One figure: eval-count vs best-archive-|IC| for all matrix cells at 50k
  budget, plus the CSI300 crossover-dividend table.
