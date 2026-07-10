import numpy as np

from evoalpha.data.synthetic import make_panel
from evoalpha.eval import metrics as M


def test_planted_signal_recoverable():
    p = make_panel(T=250, N=60, seed=3)
    # the oracle signal itself must show materially positive IC
    assert p.oracle_ic > 0.15


def test_ic_of_noise_is_small():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 80))
    b = rng.normal(size=(300, 80))
    assert abs(M.ic(a, b)) < 0.02


def test_ic_degenerate_constant():
    a = np.ones((100, 50))
    b = np.random.default_rng(1).normal(size=(100, 50))
    assert M.ic(a, b) == 0.0


def test_ic_nan_tolerant():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(200, 40))
    b = a * 2 + rng.normal(0, 0.1, size=(200, 40))
    a[:, :5] = np.nan
    v = M.ic(a, b)
    assert 0.9 < v <= 1.0


def test_mutual_corr_reflexive_and_sign():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(150, 60))
    assert M.mutual_corr(a, a) > 0.999
    assert M.mutual_corr(a, -a) < -0.999


def test_signature_corr_tracks_mutual_corr():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(150, 60))
    b = a + rng.normal(0, 0.3, size=(150, 60))
    c = rng.normal(size=(150, 60))
    days = np.arange(0, 150, 5)
    sa, sb, sc = (M.signature(x, days) for x in (a, b, c))
    assert M.signature_corr(sa, sb) > 0.7
    assert abs(M.signature_corr(sa, sc)) < 0.2


def test_stability_bounds():
    rng = np.random.default_rng(6)
    y = rng.normal(size=(200, 50))
    good = y + rng.normal(0, 0.5, size=(200, 50))   # persistently correlated
    s = M.stability(good, y)
    assert 0.75 <= s <= 1.0
