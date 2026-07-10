"""Synthetic panel data with a planted formulaic signal.

Lets the whole pipeline be validated without market data: the target return
is a noisy function of a *known* hidden formula over the features, so we know
(a) a discoverable formula exists, and (b) roughly what IC ceiling to expect.

The hidden signal (default):
    z( csrank(ts_delta($close, 5)) )  +  0.7 * z( $close / $vwap - 1 )
i.e. a 5-day momentum-rank component plus a vwap mean-reversion component --
the second deliberately echoes AutoAlpha's observed 'vwap/close' root gene.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

FEATURES: List[str] = ["open", "high", "low", "close", "volume", "vwap"]


def _zscore_cs(x: np.ndarray) -> np.ndarray:
    mu = np.nanmean(x, axis=1, keepdims=True)
    sd = np.nanstd(x, axis=1, keepdims=True) + 1e-12
    return (x - mu) / sd


def _csrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, axis=1)
    ranks = np.empty_like(x)
    idx = np.arange(x.shape[1])
    for t in range(x.shape[0]):
        ranks[t, order[t]] = idx
    return ranks / (x.shape[1] - 1)


@dataclass
class SyntheticPanel:
    X: np.ndarray          # (T, N, F)
    y: np.ndarray          # (T, N) forward returns
    feature_names: List[str]
    oracle_ic: float       # IC of the true hidden signal (upper reference)


def make_panel(T: int = 400, N: int = 80, noise: float = 3.0,
               seed: int = 42) -> SyntheticPanel:
    rng = np.random.default_rng(seed)
    F = len(FEATURES)

    # random-walk close prices per asset
    ret = rng.normal(0, 0.02, size=(T, N))
    close = 100 * np.exp(np.cumsum(ret, axis=0))
    spread = np.abs(rng.normal(0, 0.01, size=(T, N)))
    high = close * (1 + spread)
    low = close * (1 - spread)
    open_ = low + rng.random((T, N)) * (high - low)
    volume = np.exp(rng.normal(10, 1, size=(T, N)))
    vwap = close * (1 + rng.normal(0, 0.005, size=(T, N)))

    X = np.stack([open_, high, low, close, volume, vwap], axis=-1)

    # hidden signal
    delta5 = np.full((T, N), np.nan)
    delta5[5:] = close[5:] - close[:-5]
    mom = _csrank(np.nan_to_num(delta5, nan=0.0))
    rev = close / vwap - 1.0
    signal = _zscore_cs(mom) + 0.7 * _zscore_cs(rev)

    eps = rng.normal(0, noise, size=(T, N))
    y = _zscore_cs(signal) + eps          # next-period return proxy
    # report oracle IC
    from ..eval.metrics import ic
    oracle = abs(ic(signal, y))
    return SyntheticPanel(X, y, list(FEATURES), oracle)
