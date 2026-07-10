# Agents C — GFlowNet Learner (C1), QFR (C2), LLM-mutator (C3)
(one subagent each; C1 is the priority — it makes AlphaSAGE exactly the
"engine-less" ablation. Branches: `gen-gfn`, `gen-qfr`, `gen-llm`.)

Contract is FROZEN: `evoalpha/learners/base.py`. Same masking / parsing /
fallback requirements as Agent B (share a `learners/common.py` if useful).

## C1 — `evoalpha/learners/gflownet.py::GFlowNetLearner`

- Port AlphaSAGE's trajectory-balance objective; encoder can start as the
  same sequence model as Agent B (RGCN upgrade is a later PR — keep it
  swappable behind an `encode(state)` function).
- TB is off-policy native: **train directly on GA trajectories from
  `observe`** mixed 50/50 with self-sampled trajectories. logZ as a learned
  scalar. Reward = `Trajectory.reward` (already composite; do not recompute).
- Reward-shift caveat (paper-relevant): the novelty term makes reward
  non-stationary. Log TB-loss vs generation; if it diverges when the archive
  grows fast, add the replay-reweighting flag (`recompute_reward=True`, calls
  the engine's CompositeReward on stored EvalResults) and note the effect.
- `propose`: sample from the forward policy. `complete`: prefix-conditioned
  forward policy on the holed context (same interface trick as Agent B).

## C2 — `evoalpha/learners/qfr.py::QFRLearner`

- Variance-bounded REINFORCE per the QFR paper (QuantFactor_REINFORCE.pdf in
  the project): their baseline construction, on-policy on self-samples;
  GA data used only through weighted-BC pretraining (QFR's theory is
  on-policy — using GA data in the gradient invalidates it; say so in docs).

## C3 — `evoalpha/learners/llm_mutator.py::LLMMutatorLearner`

- Frozen-LLM variant (DeepMind-AlphaEvolve-style axis). `observe` = store
  top-k exemplars only (no gradients). `complete`/`propose` = prompt with
  exemplars + scores, parse the returned formula string defensively
  (whitelist ops; reject anything not parseable by `from_rpn`/a tiny infix
  parser you add under `learners/llm_parse.py`).
- Anthropic API via env var; hard budget on calls per run; cache
  prompt->completion on disk. Validity rate is a first-class metric here.

## Acceptance (all)

- Unit tests green; no engine/contract edits.
- Matched-budget synthetic run vs RandomLearner (3 seeds) with efficiency
  curves; C1 additionally: bare-GFN (engine bypass: propose-evaluate loop
  only, same Evaluator) vs GFN+engine — this is the paper's core cell.
