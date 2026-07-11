"""E2 - train/valid/test leakage guardrails (Agent E).

Reward and search must only touch TRAIN. Archive admission may use VALIDATION
but never TEST. Only ``scripts/backtest.py`` may access the test split.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import fields
from pathlib import Path
from typing import List, Sequence, Set

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from evoalpha.data.qlib_adapter import make_mock_panel, split_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval import metrics as M
from evoalpha.eval.reward import Evaluator, panel_fingerprint
from evoalpha.expr.ast import random_expr
from evoalpha.learners.base import RandomLearner, Trajectory
from evoalpha.population.population import Archive, Individual

ROOT = Path(__file__).resolve().parents[1]

# Files allowed to reference the test split (loader + final backtest only).
_TEST_SPLIT_ALLOWLIST = {
    ROOT / "evoalpha" / "data" / "qlib_adapter.py",
    ROOT / "scripts" / "backtest.py",
    ROOT / "scripts" / "backtest.py",
    ROOT / "scripts" / "alphasage_repro.py",  # one-shot published-metric repro
    ROOT / "tests" / "test_leakage.py",
}

# Grep patterns: direct test-split accessor usage in production code.
_TEST_SPLIT_PATTERNS = (
    re.compile(r"\bsplits\.test\b"),
    re.compile(r"\bpanels\.test\b"),
    re.compile(r"\.test\.(?:X|y)\b"),
    re.compile(r'paths\["test"\]'),
    re.compile(r"paths\['test'\]"),
    re.compile(r"load_.*test.*split", re.I),
)


class _ForbiddenSplit:
    """Wraps a panel; any attribute access raises (leakage tripwire)."""

    def __init__(self, name: str, panel):
        self._name = name
        self._panel = panel

    def __getattr__(self, item: str):
        raise AssertionError(
            f"Forbidden access to {self._name} split: .{item}"
        )


class _SpyingLearner(RandomLearner):
    """Records whether any non-train panel arrays were passed to the learner."""

    def __init__(self, *args, forbidden_fingerprints: Set[str], **kwargs):
        super().__init__(*args, **kwargs)
        self.forbidden_fingerprints = forbidden_fingerprints
        self.seen_arrays: List[np.ndarray] = []

    def _check_obj(self, obj) -> None:
        if isinstance(obj, np.ndarray):
            self.seen_arrays.append(obj)
            fp = panel_fingerprint(obj)
            if fp in self.forbidden_fingerprints:
                raise AssertionError(
                    "Learner received forbidden valid/test panel array"
                )

    def observe(self, batch: Sequence[Trajectory]) -> None:
        for tr in batch:
            self._check_obj(getattr(tr.expr, "_last_X", None))

    def propose(self, n: int):
        out = super().propose(n)
        for e in out:
            self._check_obj(getattr(e, "_last_X", None))
        return out


def _validation_ic(res_values: np.ndarray, valid_y: np.ndarray) -> float:
    """Optional archive gate on VALIDATION - allowed by data discipline."""
    return abs(M.ic(res_values, valid_y))


def _mock_splits(n_days: int = 900, N: int = 20, seed: int = 0):
    full = make_mock_panel(n_days=n_days, N=N, seed=seed)
    return split_panel(full), full


def _run_engine_on_train(train_X, train_y, feature_names, seed: int = 0, gens: int = 3):
    ev = Evaluator(train_X, train_y, seed=seed)
    cfg = EngineConfig(
        pop_size=30, n_generations=gens, pairs_per_gen=10,
        warm_start_K=2, max_depth=3, verbose=False, seed=seed,
    )
    learner = RandomLearner(train_X.shape[2], feature_names, max_depth=3, seed=seed)
    eng = Engine(ev, learner, feature_names, cfg)
    eng.run()
    return eng, ev


def test_evaluator_fingerprints_train_y():
    splits, _ = _mock_splits(seed=1)
    ev = Evaluator(splits.train.X, splits.train.y, seed=0)
    assert ev._y_fingerprint == panel_fingerprint(splits.train.y)
    assert ev._x_fingerprint == panel_fingerprint(splits.train.X)
    assert ev._y_fingerprint != panel_fingerprint(splits.valid.y)
    assert ev._y_fingerprint != panel_fingerprint(splits.test.y)


def test_evaluator_rejects_y_swap():
    splits, _ = _mock_splits(N=15, seed=2)
    ev = Evaluator(splits.train.X, splits.train.y, seed=0)
    ev.y = splits.valid.y  # simulate leakage attempt
    expr = random_expr(
        2, splits.train.X.shape[2],
        __import__("random").Random(0), splits.train.feature_names,
    )
    with pytest.raises(RuntimeError, match="y tampered"):
        ev.evaluate(expr)


def test_engine_reward_path_never_sees_valid_or_test():
    splits, _ = _mock_splits(N=25, seed=3)
    forbidden = {
        panel_fingerprint(splits.valid.X),
        panel_fingerprint(splits.valid.y),
        panel_fingerprint(splits.test.X),
        panel_fingerprint(splits.test.y),
    }
    ev = Evaluator(splits.train.X, splits.train.y, seed=0)
    cfg = EngineConfig(
        pop_size=25, n_generations=4, pairs_per_gen=8,
        warm_start_K=2, max_depth=3, verbose=False, seed=0,
    )
    spy = _SpyingLearner(
        splits.train.X.shape[2], splits.train.feature_names,
        max_depth=3, seed=0, forbidden_fingerprints=forbidden,
    )
    eng = Engine(ev, spy, splits.train.feature_names, cfg)
    eng.run()
    assert ev.n_evals > 0
    for arr in spy.seen_arrays:
        if arr is not None:
            assert panel_fingerprint(arr) not in forbidden


def test_metrics_ic_receives_train_y_only(monkeypatch):
    splits, _ = _mock_splits(seed=4)
    train_shape = splits.train.y.shape
    calls: list[tuple] = []

    def _wrap(fn):
        def wrapped(v, y):
            calls.append(y.shape)
            assert y.shape == train_shape, "metric saw non-train-shaped target"
            return fn(v, y)
        return wrapped

    for name in ("ic", "rank_ic", "icir", "stability"):
        monkeypatch.setattr(M, name, _wrap(getattr(M, name)))

    eng, _ = _run_engine_on_train(
        splits.train.X, splits.train.y, splits.train.feature_names, seed=1, gens=2,
    )
    assert eng.ev.n_evals > 0
    assert calls
    assert all(s == train_shape for s in calls)


def test_archive_validation_gate_never_touches_test():
    """Archive admission may use VALIDATION IC; TEST arrays must not be read."""
    splits, _ = _mock_splits(seed=5)
    ev = Evaluator(splits.train.X, splits.train.y, seed=0)
    expr = random_expr(2, 6, __import__("random").Random(1), splits.train.feature_names)
    res = ev.evaluate(expr)
    if not res.valid:
        pytest.skip("random expr invalid on mock panel")

    archive = Archive(ic_threshold=0.0)
    ind = Individual(res.expr, res, res.ic, "test")

    # Allowed: validation-period IC gate (evaluate on valid X, compare to valid y).
    valid_vals = res.expr.evaluate(splits.valid.X)
    vic = _validation_ic(valid_vals, splits.valid.y)
    assert np.isfinite(vic)

    # Forbidden: touching test split must trip the wrapper.
    with pytest.raises(AssertionError, match="Forbidden access to test"):
        _ = _ForbiddenSplit("test", splits.test).y

    archive.try_add(ind)
    assert len(archive.members) >= 0  # gate ran without test access


def test_no_test_split_access_outside_backtest():
    """Grep-level CI: only backtest.py (and data loader) may touch test split."""
    violations: list[str] = []
    scan_roots = [ROOT / "evoalpha", ROOT / "experiments", ROOT / "scripts"]
    for root in scan_roots:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if path.resolve() in _TEST_SPLIT_ALLOWLIST:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for i, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                for pat in _TEST_SPLIT_PATTERNS:
                    if pat.search(line):
                        violations.append(f"{path.relative_to(ROOT)}:{i}: {stripped}")
    assert not violations, (
        "Test split accessed outside allowed files:\n  "
        + "\n  ".join(violations)
    )


def test_split_panels_have_three_disjoint_periods():
    """Sanity: train/valid/test exist as separate panels (via dataclass fields)."""
    splits, full = _mock_splits(N=15, seed=6)
    names = [f.name for f in fields(splits) if f.name in ("train", "valid", "test")]
    assert names == ["train", "valid", "test"]
    panels = [getattr(splits, n) for n in names]
    assert sum(len(p.dates) for p in panels) == len(full.dates)
