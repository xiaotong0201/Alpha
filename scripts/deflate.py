#!/usr/bin/env python3
"""Deflated Sharpe and multiple-testing haircut for final backtest reports.

Implements the Bailey & Lopez de Prado (2014) deflated Sharpe ratio (DSR) and
a simple sqrt-log trial haircut, given the number of unique expressions tried
during search (``Evaluator.n_evals`` at run end).

Reference:
  Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
  Journal of Portfolio Management, 40(5), 94-107.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse normal CDF via bisection on _norm_cdf."""
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    lo, hi = -8.0, 8.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def expected_max_sharpe(n_trials: int, sr0: float = 0.0,
                        skew: float = 0.0, kurt: float = 3.0) -> float:
    """E[max SR] under null - Bailey & Lopez de Prado eq. (7) approximation."""
    if n_trials <= 1:
        return sr0
    euler = 0.5772156649
    z1 = _norm_ppf(1.0 - 1.0 / n_trials)
    z2 = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    emax = (1.0 - euler) * z1 + euler * z2
    return sr0 + emax * math.sqrt(
        (1.0 - skew * sr0 + ((kurt - 1.0) / 4.0) * sr0 ** 2) / max(n_trials - 1, 1)
    )


def deflated_sharpe(
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
    sr0: float = 0.0,
) -> float:
    """Probability that observed SR exceeds selection-bias-adjusted null."""
    if n_trials < 1 or n_obs < 2:
        return 0.0
    sr_star = expected_max_sharpe(n_trials, sr0=sr0, skew=skew, kurt=kurt)
    denom = math.sqrt(
        (1.0 - skew * sr0 + ((kurt - 1.0) / 4.0) * sr0 ** 2) / max(n_obs - 1, 1)
    )
    if denom <= 0:
        return 0.0
    z = (observed_sr - sr_star) / denom
    return _norm_cdf(z)


def sqrt_log_haircut(observed_sr: float, n_trials: int, n_obs: int) -> float:
    """Simple multiple-testing haircut: SR - sqrt(2 ln N / T)."""
    if n_trials <= 1 or n_obs <= 0:
        return observed_sr
    penalty = math.sqrt(2.0 * math.log(n_trials) / n_obs)
    return observed_sr - penalty


@dataclass
class DeflationReport:
    observed_sr: float
    n_trials: int
    n_obs: int
    expected_max_sr: float
    deflated_sharpe_prob: float
    haircut_sr: float


def report(
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> DeflationReport:
    emax = expected_max_sharpe(n_trials, skew=skew, kurt=kurt)
    dsr = deflated_sharpe(observed_sr, n_trials, n_obs, skew=skew, kurt=kurt)
    haircut = sqrt_log_haircut(observed_sr, n_trials, n_obs)
    return DeflationReport(observed_sr, n_trials, n_obs, emax, dsr, haircut)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Deflated Sharpe / multiple-testing haircut (Bailey & Lopez de Prado)"
    )
    ap.add_argument("--sr", type=float, required=True, help="Observed Sharpe ratio")
    ap.add_argument(
        "--n-trials", type=int, required=True,
        help="Unique expressions evaluated (Evaluator.n_evals at run end)",
    )
    ap.add_argument(
        "--n-obs", type=int, required=True,
        help="Number of return observations in the backtest window",
    )
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--kurt", type=float, default=3.0)
    args = ap.parse_args()

    r = report(args.sr, args.n_trials, args.n_obs, skew=args.skew, kurt=args.kurt)
    print("Deflation report (Bailey & Lopez de Prado, 2014)")
    print(f"  observed SR           : {r.observed_sr:.4f}")
    print(f"  unique trials (N)     : {r.n_trials}")
    print(f"  backtest obs (T)      : {r.n_obs}")
    print(f"  E[max SR | null]      : {r.expected_max_sr:.4f}")
    print(f"  deflated Sharpe prob  : {r.deflated_sharpe_prob:.4f}")
    print(f"  sqrt-log haircut SR   : {r.haircut_sr:.4f}")


if __name__ == "__main__":
    main()
