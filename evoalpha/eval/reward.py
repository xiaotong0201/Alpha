"""Evaluator (with caching) and composite reward.

Reward = IC_train + lam1(t) * Novelty(vs elite archive) + lam2(t) * Stability

- Novelty follows AlphaSAGE: 1 - max |mutual corr| against the archive.
- lam schedules follow AlphaSAGE's finding that linear decay works best:
  explore early, exploit late.
- Evaluation caching is keyed on the canonical RPN string; identical trees
  reached via different genetic paths are computed once.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from ..expr.ast import Expr
from . import metrics as M


def panel_fingerprint(arr: np.ndarray) -> str:
    """Stable identity hash for panel arrays (leakage tripwires)."""
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


@dataclass
class EvalResult:
    expr: Expr
    values: np.ndarray          # (T, N) on the training panel
    ic: float
    rank_ic: float
    icir: float
    stability: float
    valid: bool
    signature: np.ndarray


class Evaluator:
    def __init__(self, X: np.ndarray, y: np.ndarray,
                 cache_size: int = 200_000, sig_days: int = 32,
                 seed: int = 0):
        assert X.ndim == 3 and y.shape == X.shape[:2]
        self.X, self.y = X, y
        self._x_fingerprint = panel_fingerprint(X)
        self._y_fingerprint = panel_fingerprint(y)
        self._cache: "OrderedDict[str, EvalResult]" = OrderedDict()
        self._cache_size = cache_size
        rng = np.random.default_rng(seed)
        T = X.shape[0]
        self.sig_days = np.sort(rng.choice(T, size=min(sig_days, T),
                                           replace=False))
        self.n_evals = 0            # unique-expression evaluation budget meter
        self.n_calls = 0

    def _assert_panel_integrity(self) -> None:
        if panel_fingerprint(self.y) != self._y_fingerprint:
            raise RuntimeError("y tampered")
        if panel_fingerprint(self.X) != self._x_fingerprint:
            raise RuntimeError("X tampered")

    def evaluate(self, expr: Expr) -> EvalResult:
        self._assert_panel_integrity()
        key = expr.key()
        self.n_calls += 1
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        self.n_evals += 1
        try:
            vals = expr.evaluate(self.X)
            finite_frac = np.isfinite(vals).mean()
            per_day_std = np.nanstd(vals, axis=1)
            degenerate = (finite_frac < 0.5) or (np.nanmedian(per_day_std) < 1e-10)
            if degenerate:
                res = EvalResult(expr, vals, 0.0, 0.0, 0.0, 0.0, False,
                                 np.zeros(1))
            else:
                res = EvalResult(
                    expr, vals,
                    ic=abs(M.ic(vals, self.y)),           # sign-free, cf. AutoAlpha
                    rank_ic=abs(M.rank_ic(vals, self.y)),
                    icir=abs(M.icir(vals, self.y)),
                    stability=M.stability(vals, self.y),
                    valid=True,
                    signature=M.signature(vals, self.sig_days),
                )
        except Exception:
            res = EvalResult(expr, np.zeros_like(self.y), 0.0, 0.0, 0.0, 0.0,
                             False, np.zeros(1))
        self._cache[key] = res
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return res


@dataclass
class RewardConfig:
    lam_novelty: float = 0.15
    lam_stability: float = 0.10
    decay_steps: int = 200          # generations until lambdas reach floor
    lam_floor_frac: float = 0.2     # floor = frac * initial


class CompositeReward:
    """reward(result, archive, t) -> float; also returns components for logs."""

    def __init__(self, cfg: RewardConfig = RewardConfig()):
        self.cfg = cfg

    def _lam(self, lam0: float, t: int) -> float:
        c = self.cfg
        frac = max(1.0 - t / max(c.decay_steps, 1), c.lam_floor_frac)
        return lam0 * frac

    def __call__(self, res: EvalResult, archive, t: int) -> Tuple[float, Dict]:
        if not res.valid:
            return 0.0, {"ic": 0.0, "novelty": 0.0, "stability": 0.0}
        novelty = archive.novelty(res)
        r = (res.ic
             + self._lam(self.cfg.lam_novelty, t) * novelty
             + self._lam(self.cfg.lam_stability, t) * res.stability)
        return r, {"ic": res.ic, "novelty": novelty,
                   "stability": res.stability}
