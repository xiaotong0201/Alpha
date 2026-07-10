# Agent A — Infrastructure & Data

## Deliverables
1. `evoalpha/data.py`: Qlib-based CSI300 daily data loader (2010–2024 typical
   split: train ≤2019 / valid 2020 / test 2021+; make splits a config).
   Features: open/high/low/close/volume/vwap, forward return targets (Δ=1, 5, 10, 20d).
2. `evoalpha/evaluator.py`: implements `Evaluator`.
   - `evaluate(exprs)`: batch-compute alpha value matrices via AlphaGen's
     expression engine on GPU tensors; return train IC, rolling ICIR (20d windows),
     validity flag (NaN ratio < 5%, non-constant cross-section).
   - `mutual_ic(expr, others)`: cache every evaluated expression's normalized
     value matrix (LRU, ~5k entries, fp16) — this is the hot path for Novelty
     and archive admission. Add a PCA-sketch fast path (AutoAlpha §3.2):
     project value matrices to 16 principal components, prefilter by sketch
     similarity, exact mutual-IC only for sketch-sim > 0.6.
3. `configs/data_csi300.yaml`.

## Acceptance
- Evaluating 1,000 random depth≤3 expressions end-to-end < 60s on one GPU.
- Unit test: hand-computed IC for `(close-open)/(high-low)` matches engine.
