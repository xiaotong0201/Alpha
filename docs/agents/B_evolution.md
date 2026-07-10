# Agent B — SelfImitation REINFORCE Learner       (branch: `gen-sil`)

First real learner; proves the harness extracts signal from GA data.
Read `evoalpha/learners/base.py` first — the contract is FROZEN.

## Deliverable

`evoalpha/learners/self_imitation.py::SelfImitationLearner(Learner)`

- **Model**: token-level autoregressive policy over the RPN vocabulary
  (features, consts bucketized, `op` and `op@window` tokens, EOS). Start with
  a 2-layer GRU or small Transformer (torch). Vocab built from
  `expr/ops.py::OP_REGISTRY` + `DEFAULT_WINDOWS` + feature names — do NOT
  hardcode.
- **observe(batch)**: push to an internal store;
  every call runs `train_batches` steps of reward-weighted behavior cloning on
  the top-quantile slice (use `ReplayBuffer.sample(top_quantile=0.2)`), plus
  (flag-gated) a small on-policy REINFORCE step with entropy bonus on
  self-sampled expressions. Weighted-BC first — it must work alone.
- **propose(n)**: temperature sampling; parse via `expr/ast.py::from_rpn`;
  reject invalid/over-depth and resample (cap retries, then fall back to
  `random_expr`). Report validity rate.
- **complete(holed, path, depth_budget)**: serialize the context (RPN of the
  holed tree with `<HOLE>` marker), condition the policy, decode only the
  missing subtree with a depth-budget mask. If the model is untrained
  (< `min_observations`), fall back to random — the engine's p-schedule
  assumes this degrades gracefully.
- **Masking**: during decoding, mask tokens that cannot lead to a valid
  completion within remaining depth/arity budget (see AlphaGen §3.1 for the
  standard validity-mask construction).

## Acceptance

- Unit tests: RPN vocab roundtrip; masked decoding never emits invalid exprs;
  `complete` respects depth budget on 200 random holes.
- On `data/synthetic.py` with matched budget (Evaluator.n_evals = 30k, 3 seeds):
  SelfImitationLearner+engine reaches the oracle-recovering elite in fewer
  evals than RandomLearner+engine (report the efficiency curve, engine already
  logs it). If it does not, document why before optimizing further.
