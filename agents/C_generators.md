# Agents C1/C2/C3 — Generators (one subagent each, same contract)

Each wraps an existing learner behind `AlphaGenerator`. Shared requirements:
- Tokenizer/vocab shared via `evoalpha/vocab.py` (extract from AlphaGen).
- `train_step(batch)` must handle mixed-origin batches:
  * on-policy samples (origin=="policy"): learner's native loss.
  * off-policy GA samples: REINFORCE/QFR use reward-weighted behavior cloning
    on top-decile only (self-imitation); GFlowNet feeds them straight into
    trajectory-balance loss (valid off-policy — note this asymmetry in logs).
- `complete(prefix)`: run the forward policy conditioned on the prefix state.
  For GFlowNet, the partial AST embedding comes from the RGCN encoder.

C1 REINFORCE: port AlphaGen's LSTM policy; entropy bonus; moving-average baseline.
C2 QFR: implement QuantFactor REINFORCE's variance-bounded baseline on top of C1
   (paper: Zhao et al. 2024, arXiv 2409.05144). Reuse C1's network; only the
   advantage estimator differs — keep the diff minimal for a clean ablation.
C3 GFlowNet: port AlphaSAGE's forward policy + RGCN encoder + TB loss. Keep
   AlphaSAGE's SA/NOV rewards OUT of the learner — novelty lives in
   evoalpha/rewards.py so all three learners see the SAME reward. (This is a
   deliberate deviation from AlphaSAGE and must be stated in the paper.)

## Acceptance (each)
- Bare-learner run (`shell.enabled=False`) on CSI300, 50k eval budget, reaches
  archive IC within a sanity band (REINFORCE ≥ 0.03 as a floor).
- `complete()` property test: 1k random prefixes -> 100% parseable completions.
