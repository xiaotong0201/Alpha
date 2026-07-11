"""Tests for qlib CSI300 adapter and torch evaluator (Agent A)."""
from __future__ import annotations

import random
import time

import numpy as np
import pytest

from evoalpha.data.qlib_adapter import (
    FEATURES,
    DataConfig,
    PanelData,
    QlibNotAvailableError,
    business_days,
    check_qlib_available,
    compute_forward_returns,
    frames_to_panel,
    load_splits,
    make_mock_panel,
    split_panel,
)
from evoalpha.eval import metrics as M
from evoalpha.eval.reward import Evaluator
from evoalpha.eval.torch_executor import TorchEvaluator, assert_torch_numpy_consistent
from evoalpha.expr.ast import from_rpn, random_expr


# ---------------------------------------------------------------------------
# adapter contract
# ---------------------------------------------------------------------------

def test_shape_contract_matches_synthetic():
    p = make_mock_panel(n_days=200, N=30, seed=1)
    assert p.X.dtype == np.float64
    assert p.y.dtype == np.float64
    assert p.X.shape == (200, 30, len(FEATURES))
    assert p.y.shape == (200, 30)
    assert p.feature_names == list(FEATURES)


def test_splits_are_separate_panels():
    full = make_mock_panel(start="2018-01-01", n_days=900, N=40, seed=2)
    splits = split_panel(full)
    assert splits.train.X.ndim == 3
    assert splits.valid.X.ndim == 3
    assert splits.test.X.ndim == 3
    # boundaries: train ≤2019, valid=2020 H1, test=2020 H2+
    assert splits.train.dates.max() <= np.datetime64("2019-12-31")
    assert splits.valid.dates.min() > np.datetime64("2019-12-31")
    assert splits.valid.dates.max() <= np.datetime64("2020-06-30")
    assert splits.test.dates.min() > np.datetime64("2020-06-30")
    # never concatenated: day counts sum to full span
    n = len(splits.train.dates) + len(splits.valid.dates) + len(splits.test.dates)
    assert n == len(full.dates)


def test_forward_returns_hand_computed():
    close = np.array([[10.0, 20.0], [11.0, np.nan], [12.0, 24.0]], dtype=np.float64)
    y = compute_forward_returns(close, horizon=1)
    assert np.isclose(y[0, 0], 0.1)
    assert np.isnan(y[0, 1])
    assert np.isclose(y[1, 0], 12.0 / 11.0 - 1.0)
    assert np.isnan(y[-1, 0])


def test_membership_nan_outside_index():
    T, N, F = 5, 3, len(FEATURES)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(T, N, F))
    dates = business_days("2020-01-01", T)
    inst = ["A", "B", "C"]
    membership = np.array([
        [True, True, False],
        [True, False, False],
        [False, True, True],
        [True, True, True],
        [False, False, True],
    ])
    p = frames_to_panel(X, dates, inst, FEATURES, horizon=1, membership=membership)
    assert np.isnan(p.X[0, 2, 0])
    assert np.isfinite(p.X[0, 0, 0])
    assert np.isnan(p.y[0, 2])


def test_data_config_from_yaml():
    from pathlib import Path
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "data_csi300.yaml"
    try:
        cfg = DataConfig.from_yaml(cfg_path)
    except QlibNotAvailableError:
        pytest.skip("PyYAML not installed")
    assert cfg.market == "csi300"
    assert cfg.provider_uri == "data/qlib_data/cn_data_rolling"
    assert cfg.end == "2024-12-31"
    assert cfg.train_end == "2020-12-31"
    assert cfg.valid_end == "2021-12-31"
    assert cfg.horizon == 1
    assert tuple(cfg.horizons) == (1, 5, 10, 20)
    assert list(cfg.feature_names) == list(FEATURES)


def test_qlib_unavailable_raises_clear_error():
    ok, msg = check_qlib_available(provider_uri="/nonexistent/qlib/path")
    assert not ok
    assert "qlib" in msg.lower() or "pyqlib" in msg.lower()
    cfg = DataConfig(provider_uri="/nonexistent/qlib/path")
    with pytest.raises(QlibNotAvailableError) as exc:
        load_splits(cfg, use_cache=False)
    assert "qlib" in str(exc.value).lower() or "pyqlib" in str(exc.value).lower()


def test_load_splits_with_mocked_qlib(tmp_path, monkeypatch):
    """Exercise qlib loader path without pyqlib install or network download."""
    panel = make_mock_panel(start="2018-06-01", n_days=120, N=8, seed=0, horizon=5)
    monkeypatch.setattr(
        "evoalpha.data.qlib_adapter._load_from_qlib",
        lambda cfg: panel,
    )
    monkeypatch.setattr(
        "evoalpha.data.qlib_adapter.check_qlib_available",
        lambda provider_uri=None: (True, "ok"),
    )

    cfg = DataConfig(
        start="2018-06-01",
        end="2018-11-30",
        train_end="2018-08-31",
        valid_end="2018-09-30",
        cache_dir=str(tmp_path / "cache"),
        horizon=5,
    )
    splits = load_splits(cfg, use_cache=False)
    assert splits.horizon == 5
    assert splits.train.X.shape[2] == len(FEATURES)
    assert splits.valid.X.shape[0] > 0
    assert splits.test.X.shape[0] > 0
    assert splits.train.dates.max() <= np.datetime64("2018-08-31")
    assert splits.test.dates.min() > np.datetime64("2018-09-30")

    # cache round-trip
    splits2 = load_splits(cfg, use_cache=True)
    assert splits2.train.X.shape == splits.train.X.shape


@pytest.mark.skipif(
    not check_qlib_available("data/qlib_data/cn_data_rolling")[0],
    reason="cn_data_rolling not built in this environment",
)
def test_load_real_csi300_if_available():
    from pathlib import Path

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "data_csi300.yaml"
    splits = load_splits(config_path=cfg_path, use_cache=True)
    assert splits.train.X.shape[0] > 100
    assert splits.valid.X.shape[0] > 0
    assert splits.test.X.shape[0] > 0
    assert splits.train.X.shape[2] == 6
    assert splits.train.dates.max() <= np.datetime64("2020-12-31")
    assert splits.valid.dates.min() > np.datetime64("2020-12-31")
    assert splits.valid.dates.max() <= np.datetime64("2021-12-31")
    assert splits.test.dates.min() > np.datetime64("2021-12-31")
    assert splits.test.dates.max() <= np.datetime64("2024-12-31")


# ---------------------------------------------------------------------------
# hand IC: div(sub($close,$open), sub($high,$low)) on one month
# ---------------------------------------------------------------------------

def _month_range(month: str) -> tuple[np.ndarray, np.ndarray]:
    """First and exclusive upper bound for ``YYYY-MM``."""
    year, mon = map(int, month.split("-"))
    start = np.datetime64(f"{month}-01")
    if mon == 12:
        end = np.datetime64(f"{year + 1}-01-01")
    else:
        end = np.datetime64(f"{year}-{mon + 1:02d}-01")
    return start, end


def _reference_formula_ic(panel: PanelData, month: str) -> float:
    """Hand-compute mean daily cross-sectional IC for the reference alpha."""
    start, end = _month_range(month)
    mask = (panel.dates >= start) & (panel.dates < end)
    idx = np.where(mask)[0]
    fn = {n: i for i, n in enumerate(panel.feature_names)}
    close = panel.X[idx, :, fn["close"]]
    open_ = panel.X[idx, :, fn["open"]]
    high = panel.X[idx, :, fn["high"]]
    low = panel.X[idx, :, fn["low"]]
    num = close - open_
    den = high - low
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = np.where(np.abs(den) < 1e-8, np.nan, num / den)
    y = panel.y[idx]
    return M.ic(alpha, y)


def test_hand_ic_reference_formula():
    panel = make_mock_panel(start="2020-06-01", n_days=120, N=60, seed=42)
    month_panel = PanelData(
        X=panel.X,
        y=panel.y,
        feature_names=panel.feature_names,
        dates=panel.dates,
        instruments=panel.instruments,
    )
    hand = _reference_formula_ic(month_panel, "2020-06")

    tokens = ["$close", "$open", "sub", "$high", "$low", "sub", "div"]
    expr = from_rpn(tokens, FEATURES)
    june = (panel.dates >= np.datetime64("2020-06-01")) & (
        panel.dates < np.datetime64("2020-07-01")
    )
    X_m = panel.X[june]
    y_m = panel.y[june]
    vals = expr.evaluate(X_m)
    eval_ic = M.ic(vals, y_m)

    assert abs(hand - eval_ic) < 1e-6


# ---------------------------------------------------------------------------
# torch consistency + throughput benchmark
# ---------------------------------------------------------------------------

def test_torch_matches_numpy_on_random_exprs():
    panel = make_mock_panel(n_days=250, N=50, seed=7)
    rng = random.Random(99)
    exprs = [random_expr(rng.randint(0, 3), len(FEATURES), rng, FEATURES)
             for _ in range(50)]
    assert_torch_numpy_consistent(panel.X, exprs, atol=1e-5)


def test_torch_evaluator_api_matches_evaluator():
    panel = make_mock_panel(n_days=180, N=40, seed=3)
    rng = random.Random(1)
    expr = random_expr(2, len(FEATURES), rng, FEATURES)
    ev = Evaluator(panel.X, panel.y, seed=0)
    tev = TorchEvaluator(panel.X, panel.y, seed=0)
    r1 = ev.evaluate(expr)
    r2 = tev.evaluate(expr)
    assert r1.valid == r2.valid
    assert abs(r1.ic - r2.ic) < 1e-6
    assert ev.n_evals == tev.n_evals == 1
    # cache hit
    ev.evaluate(expr)
    tev.evaluate(expr)
    assert ev.n_evals == tev.n_evals == 1
    assert ev.n_calls == tev.n_calls == 2


def test_eval_1000_random_depth_le_3_under_60s():
    panel = make_mock_panel(n_days=400, N=80, seed=11)
    tev = TorchEvaluator(panel.X, panel.y, seed=0)
    rng = random.Random(123)
    exprs = [random_expr(rng.randint(0, 3), len(FEATURES), rng, FEATURES)
             for _ in range(1000)]
    t0 = time.perf_counter()
    for e in exprs:
        tev.evaluate(e)
    elapsed = time.perf_counter() - t0
    assert tev.n_calls == 1000
    assert tev.n_evals <= 1000
    assert elapsed < 60.0, f"1000 evals took {elapsed:.2f}s (budget 60s)"
    # record timing for CI logs
    print(f"\n[adapter-bench] 1000 depth<=3 evals: {elapsed:.3f}s "
          f"(device={tev.device})")
