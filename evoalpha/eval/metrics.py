"""Alpha quality metrics.

Everything is backtest-free and vectorized (AlphaEval philosophy): metrics are
per-day cross-sectional statistics averaged over time, so they parallelize and
compose into rewards cheaply.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

EPS = 1e-12


def _daily_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-day cross-sectional Pearson corr of two (T, N) panels, NaN-aware.

    Returns shape (T,) with NaN for days having < 3 joint-valid names.
    """
    mask = np.isfinite(a) & np.isfinite(b)
    cnt = mask.sum(axis=1).astype(float)
    a0 = np.where(mask, a, 0.0)
    b0 = np.where(mask, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = a0.sum(1) / cnt
        mb = b0.sum(1) / cnt
        da = np.where(mask, a - ma[:, None], 0.0)
        db = np.where(mask, b - mb[:, None], 0.0)
        cov = (da * db).sum(1) / cnt
        sa = np.sqrt((da * da).sum(1) / cnt)
        sb = np.sqrt((db * db).sum(1) / cnt)
        corr = cov / (sa * sb + EPS)
    corr[cnt < 3] = np.nan
    return corr


def _csrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.where(np.isnan(x), np.inf, x), axis=1)
    ranks = np.empty_like(x, dtype=float)
    idx = np.arange(x.shape[1])
    for t in range(x.shape[0]):
        ranks[t, order[t]] = idx
    return np.where(np.isfinite(x), ranks, np.nan)


def ic(values: np.ndarray, target: np.ndarray) -> float:
    """Mean daily cross-sectional Pearson IC. NaN-safe; returns 0.0 if the
    alpha is degenerate (constant / all-NaN)."""
    series = _daily_pearson(values, target)
    if np.all(np.isnan(series)):
        return 0.0
    return float(np.nanmean(series))


def rank_ic(values: np.ndarray, target: np.ndarray) -> float:
    return ic(_csrank(values), _csrank(target))


def ic_series(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    return _daily_pearson(values, target)


def icir(values: np.ndarray, target: np.ndarray) -> float:
    s = _daily_pearson(values, target)
    m, sd = np.nanmean(s), np.nanstd(s)
    if not np.isfinite(m) or sd < EPS:
        return 0.0
    return float(m / sd)


def stability(values: np.ndarray, target: np.ndarray, n_chunks: int = 4) -> float:
    """Temporal stability in [0, 1]: fraction of time chunks whose chunk-IC
    has the same sign as (and at least 30% the magnitude of) the full IC.
    A cheap proxy for AlphaEval's stability dimension."""
    full = ic(values, target)
    if abs(full) < 1e-4:
        return 0.0
    s = _daily_pearson(values, target)
    chunks = np.array_split(s, n_chunks)
    ok = 0
    for c in chunks:
        m = np.nanmean(c)
        if np.isfinite(m) and np.sign(m) == np.sign(full) and abs(m) >= 0.3 * abs(full):
            ok += 1
    return ok / n_chunks


def mutual_corr(values_a: np.ndarray, values_b: np.ndarray) -> float:
    """Mean daily cross-sectional correlation between two alphas' values --
    the 'similarity' of AutoAlpha / mutual-IC of AlphaGen."""
    series = _daily_pearson(values_a, values_b)
    if np.all(np.isnan(series)):
        return 0.0
    return float(np.nanmean(series))


def signature(values: np.ndarray, day_idx: np.ndarray) -> np.ndarray:
    """Cheap fingerprint for dedup: z-scored values on a fixed day subsample,
    flattened. Correlation of signatures approximates mutual_corr
    (AutoAlpha's PCA-similarity plays the same role)."""
    v = values[day_idx]
    mu = np.nanmean(v, axis=1, keepdims=True)
    sd = np.nanstd(v, axis=1, keepdims=True) + EPS
    z = (v - mu) / sd
    return np.nan_to_num(z, nan=0.0).ravel()


def signature_corr(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    sa, sb = sig_a - sig_a.mean(), sig_b - sig_b.mean()
    denom = np.linalg.norm(sa) * np.linalg.norm(sb) + EPS
    return float(sa @ sb / denom)
