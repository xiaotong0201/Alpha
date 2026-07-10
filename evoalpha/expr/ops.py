"""Operator registry for formulaic alphas.

All operators act on panel arrays of shape (T, N): T trading days, N assets.
Rolling operators additionally take an integer window and operate along axis 0
(time). NaN padding is used for the warm-up region so downstream IC computation
can mask it out.

Conventions
-----------
- Every op is registered in ``OP_REGISTRY`` keyed by name.
- ``arity``  : number of child *expressions* (1 or 2).
- ``windowed``: whether the op takes a rolling window parameter.
- Implementations must be NaN-tolerant and never raise on edge cases
  (division by zero, log of negatives, ...) -- they return NaN/0 instead,
  matching common alpha-mining practice (cf. AlphaGen / AlphaSAGE codebases).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

EPS = 1e-8


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rolling_view(x: np.ndarray, w: int) -> np.ndarray:
    """Return sliding windows of shape (T - w + 1, w, N) over axis 0."""
    return np.lib.stride_tricks.sliding_window_view(x, w, axis=0).swapaxes(1, 2)


def _pad_head(out: np.ndarray, w: int, T: int) -> np.ndarray:
    pad = np.full((w - 1,) + out.shape[1:], np.nan)
    res = np.concatenate([pad, out], axis=0)
    assert res.shape[0] == T
    return res


def _nan_to(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), x, np.nan)


# ---------------------------------------------------------------------------
# elementwise unary
# ---------------------------------------------------------------------------

def op_neg(x):
    return -x


def op_abs(x):
    return np.abs(x)


def op_sign(x):
    return np.sign(x)


def op_log(x):
    """Sign-preserving log: sign(x) * log(1 + |x|). Safe for all inputs."""
    return np.sign(x) * np.log1p(np.abs(x))


def op_csrank(x):
    """Cross-sectional rank in [0, 1] per day, NaN-aware."""
    T, N = x.shape
    order = np.argsort(np.where(np.isnan(x), np.inf, x), axis=1)
    ranks = np.empty_like(x)
    rng_idx = np.arange(N)
    for t in range(T):  # loop over days; N is the vectorized axis in argsort
        ranks[t, order[t]] = rng_idx
    valid = ~np.isnan(x)
    cnt = valid.sum(axis=1, keepdims=True).astype(float)
    cnt[cnt <= 1] = np.nan
    out = ranks / (cnt - 1.0)
    return np.where(valid, out, np.nan)


# ---------------------------------------------------------------------------
# elementwise binary
# ---------------------------------------------------------------------------

def op_add(x, y):
    return x + y


def op_sub(x, y):
    return x - y


def op_mul(x, y):
    return x * y


def op_div(x, y):
    return _nan_to(x / np.where(np.abs(y) < EPS, np.nan, y))


# ---------------------------------------------------------------------------
# rolling unary  (window along time axis)
# ---------------------------------------------------------------------------

def op_ts_mean(x, w):
    v = _rolling_view(x, w)
    return _pad_head(np.nanmean(v, axis=1), w, x.shape[0])


def op_ts_std(x, w):
    v = _rolling_view(x, w)
    return _pad_head(np.nanstd(v, axis=1), w, x.shape[0])


def op_ts_max(x, w):
    v = _rolling_view(x, w)
    return _pad_head(np.nanmax(v, axis=1), w, x.shape[0])


def op_ts_min(x, w):
    v = _rolling_view(x, w)
    return _pad_head(np.nanmin(v, axis=1), w, x.shape[0])


def op_ts_delta(x, w):
    out = np.full_like(x, np.nan)
    out[w:] = x[w:] - x[:-w]
    return out


def op_ts_rank(x, w):
    """Rank of today's value within its own trailing window, in [0, 1]."""
    v = _rolling_view(x, w)  # (T-w+1, w, N)
    last = v[:, -1:, :]
    lt = np.nansum(v < last, axis=1).astype(float)
    valid = np.sum(~np.isnan(v), axis=1).astype(float)
    valid[valid <= 1] = np.nan
    return _pad_head(lt / (valid - 1.0), w, x.shape[0])


# ---------------------------------------------------------------------------
# rolling binary
# ---------------------------------------------------------------------------

def op_ts_corr(x, y, w):
    """Rolling Pearson correlation between two series over trailing window."""
    vx, vy = _rolling_view(x, w), _rolling_view(y, w)
    mx = np.nanmean(vx, axis=1, keepdims=True)
    my = np.nanmean(vy, axis=1, keepdims=True)
    cov = np.nanmean((vx - mx) * (vy - my), axis=1)
    sx = np.nanstd(vx, axis=1)
    sy = np.nanstd(vy, axis=1)
    denom = sx * sy
    out = _nan_to(cov / np.where(denom < EPS, np.nan, denom))
    return _pad_head(out, w, x.shape[0])


def op_ts_cov(x, y, w):
    vx, vy = _rolling_view(x, w), _rolling_view(y, w)
    mx = np.nanmean(vx, axis=1, keepdims=True)
    my = np.nanmean(vy, axis=1, keepdims=True)
    return _pad_head(np.nanmean((vx - mx) * (vy - my), axis=1), w, x.shape[0])


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Op:
    name: str
    arity: int         # number of child expressions
    windowed: bool     # takes a rolling window parameter
    fn: Callable


OP_REGISTRY: Dict[str, Op] = {}


def _reg(name: str, arity: int, windowed: bool, fn: Callable) -> None:
    OP_REGISTRY[name] = Op(name, arity, windowed, fn)


_reg("neg", 1, False, op_neg)
_reg("abs", 1, False, op_abs)
_reg("sign", 1, False, op_sign)
_reg("log", 1, False, op_log)
_reg("csrank", 1, False, op_csrank)

_reg("add", 2, False, op_add)
_reg("sub", 2, False, op_sub)
_reg("mul", 2, False, op_mul)
_reg("div", 2, False, op_div)

_reg("ts_mean", 1, True, op_ts_mean)
_reg("ts_std", 1, True, op_ts_std)
_reg("ts_max", 1, True, op_ts_max)
_reg("ts_min", 1, True, op_ts_min)
_reg("ts_delta", 1, True, op_ts_delta)
_reg("ts_rank", 1, True, op_ts_rank)

_reg("ts_corr", 2, True, op_ts_corr)
_reg("ts_cov", 2, True, op_ts_cov)

DEFAULT_WINDOWS: Tuple[int, ...] = (3, 5, 10, 20, 40)

# Bucketized constants shared with sequence-learner vocab (0.25 step, [-2, 2]).
BUCKET_CONSTS: Tuple[float, ...] = tuple(
    round(x, 2) for x in np.arange(-2.0, 2.01, 0.25)
)

UNARY_OPS = [o for o in OP_REGISTRY.values() if o.arity == 1 and not o.windowed]
BINARY_OPS = [o for o in OP_REGISTRY.values() if o.arity == 2 and not o.windowed]
ROLL1_OPS = [o for o in OP_REGISTRY.values() if o.arity == 1 and o.windowed]
ROLL2_OPS = [o for o in OP_REGISTRY.values() if o.arity == 2 and o.windowed]
ALL_OPS = list(OP_REGISTRY.values())
