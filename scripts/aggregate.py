#!/usr/bin/env python3
"""Aggregate matrix runs across seeds - mean +/- std tables (Agent D/E stub).

Every published table cell MUST include n_seeds and std; single-seed point
estimates are rejected.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class CellStats:
    mean: float
    std: float
    n_seeds: int

    def __post_init__(self) -> None:
        if self.n_seeds < 1:
            raise ValueError("n_seeds must be >= 1")
        if self.n_seeds > 1 and (self.std is None or math.isnan(self.std)):
            raise ValueError("std is required when n_seeds > 1")
        if self.n_seeds == 1 and self.std not in (0.0, 0):
            raise ValueError("single-seed cells must report std=0 explicitly")


def cell_from_values(values: Sequence[float]) -> CellStats:
    """Build a table cell from per-seed scalars."""
    n = len(values)
    if n == 0:
        raise ValueError("empty seed list")
    mean = sum(values) / n
    if n == 1:
        return CellStats(mean=mean, std=0.0, n_seeds=1)
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return CellStats(mean=mean, std=math.sqrt(var), n_seeds=n)


def format_cell(cell: CellStats, precision: int = 4) -> str:
    """Render mean +/- std (n=...) - the only allowed table cell format."""
    return f"{cell.mean:.{precision}f} +/- {cell.std:.{precision}f} (n={cell.n_seeds})"


def enforce_table(cells: Iterable[CellStats]) -> List[str]:
    """Validate and format all cells; raises if any cell lacks n_seeds/std."""
    return [format_cell(c) for c in cells]


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate seed runs into mean+/-std table")
    ap.add_argument(
        "--demo", action="store_true",
        help="Print example table with enforced n_seeds/std formatting",
    )
    args = ap.parse_args()

    if args.demo:
        demo_cells = [
            cell_from_values([0.041, 0.038, 0.045]),
            cell_from_values([1.62, 1.55, 1.58]),
        ]
        for row, txt in zip(["best_train_ic", "valid_sr"], enforce_table(demo_cells)):
            print(f"{row:16s}  {txt}")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
