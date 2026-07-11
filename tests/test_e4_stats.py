"""E4 - deflated Sharpe and aggregate table hygiene (Agent E)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate import CellStats, cell_from_values, enforce_table, format_cell  # noqa: E402
from deflate import deflated_sharpe, report, sqrt_log_haircut  # noqa: E402


def test_deflated_sharpe_monotone_in_n_trials():
    sr, n_obs = 1.5, 252
    p_low = deflated_sharpe(sr, n_trials=100, n_obs=n_obs)
    p_high = deflated_sharpe(sr, n_trials=50_000, n_obs=n_obs)
    assert 0.0 <= p_low <= 1.0
    assert 0.0 <= p_high <= 1.0
    assert p_high <= p_low  # more trials -> harder to beat null


def test_sqrt_log_haircut_reduces_sr_with_many_trials():
    sr, n_obs = 1.71, 252
    assert sqrt_log_haircut(sr, n_trials=1, n_obs=n_obs) == sr
    assert sqrt_log_haircut(sr, n_trials=50_000, n_obs=n_obs) < sr


def test_report_fields():
    r = report(1.71, n_trials=50_000, n_obs=252)
    assert r.observed_sr == 1.71
    assert r.n_trials == 50_000
    assert math.isfinite(r.expected_max_sr)
    assert 0.0 <= r.deflated_sharpe_prob <= 1.0


def test_cell_from_values_requires_std_for_multi_seed():
    c = cell_from_values([0.04, 0.05, 0.03])
    assert c.n_seeds == 3
    assert c.std > 0
    assert "n=3" in format_cell(c)


def test_single_seed_must_report_std_zero():
    c = cell_from_values([0.041])
    assert c.n_seeds == 1 and c.std == 0.0
    with pytest.raises(ValueError, match="std=0"):
        CellStats(mean=0.04, std=0.01, n_seeds=1)


def test_enforce_table_rejects_bare_point_estimate():
    with pytest.raises(ValueError):
        CellStats(mean=0.04, std=float("nan"), n_seeds=2)
    cells = [cell_from_values([0.04, 0.05])]
    rows = enforce_table(cells)
    assert rows[0].endswith("(n=2)")
