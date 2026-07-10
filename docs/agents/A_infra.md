# Agent A — Real Data & Fast Evaluator            (branch: `infra`)

The synthetic pipeline is done. Your job is the CSI300 real-data phase.

## Deliverables

1. `evoalpha/data/qlib_adapter.py`
   - Loader returning the same shape contract as `data/synthetic.py`:
     `X: (T, N, F) float64`, `y: (T, N)` forward returns, `feature_names`.
   - Features: open/high/low/close/volume/vwap (qlib CSI300 daily).
   - Targets: forward returns for horizons Δ ∈ {1, 5, 10, 20} (config).
   - Splits as config, default train ≤2019 / valid 2020 / test 2021+.
     Return three panels; NEVER concatenate them.
   - Universe handling: fixed N with NaN for names outside the index that
     day (our metrics are NaN-aware; do not forward-fill prices).
2. `evoalpha/eval/torch_executor.py` (optional but valuable)
   - Batched GPU evaluation of many expressions on the same panel. Must be
     numerically consistent with `expr/ast.py::Expr.evaluate` (tolerance
     1e-5); add a consistency test that runs both paths on 50 random exprs.
   - Keep the `Evaluator` public API identical (`evaluate(expr) -> EvalResult`,
     `.n_evals` budget meter). Engine must not notice the swap.
3. `configs/data_csi300.yaml`.

## Constraints

- Do not modify `expr/`, `engine.py`, or the `Learner` contract.
- pyqlib data download may require the user's environment; make the loader
  degrade gracefully (clear error + pointer to qlib setup docs).

## Acceptance

- `pytest tests/ -k adapter` green (write the tests).
- 1,000 random depth≤3 expressions evaluated < 60 s (report actual timing).
- Hand-computed IC of `div(sub($close,$open), sub($high,$low))` on one month
  of real data matches the evaluator to 1e-6.
