#!/usr/bin/env python3
"""Final TEST-period backtest — the ONLY script allowed to touch the test split.

Search/reward/archive code must never import or evaluate on ``splits.test``.
See ``tests/test_leakage.py`` for the grep guardrail.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evoalpha.data.qlib_adapter import DataConfig, load_splits, make_mock_panel, split_panel


def main() -> None:
    ap = argparse.ArgumentParser(description="Test-split backtest (stub)")
    ap.add_argument("--mock", action="store_true", help="Use synthetic mock panel")
    ap.add_argument("--config", type=str, default="configs/data_csi300.yaml")
    args = ap.parse_args()

    if args.mock:
        full = make_mock_panel(n_days=400, N=30, seed=0)
        splits = split_panel(full)
    else:
        cfg = DataConfig.from_yaml(args.config)
        splits = load_splits(cfg, use_cache=True)

    # ONLY this file may access the test split for evaluation.
    test = splits.test
    print(f"backtest stub: test panel T={test.X.shape[0]} N={test.X.shape[1]}")
    print("(Full combiner + SR reporting wired by Agent D.)")


if __name__ == "__main__":
    main()
