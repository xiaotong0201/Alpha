#!/usr/bin/env python3
"""Build AlphaSAGE cn_data_rolling via baostock (E1 unblock).

Wraps vendor/AlphaSAGE/src/data_collection/fetch_baostock_data.py without
modifying vendor code. Default mode fetches CSI300 universe only (~694 symbols)
for faster partial builds; use --full for all A-shares.

Usage (from evoalpha root):
    PYTHONPATH=vendor/AlphaSAGE/src python scripts/build_cn_data_rolling.py
    PYTHONPATH=vendor/AlphaSAGE/src python scripts/build_cn_data_rolling.py --full
    PYTHONPATH=vendor/AlphaSAGE/src python scripts/build_cn_data_rolling.py \\
        --use-cached-basic-info --use-cached-adjust-factor --max-workers 2
    PYTHONPATH=vendor/AlphaSAGE/src python scripts/build_cn_data_rolling.py --dump-only
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
from typing import List

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
VENDOR_SRC = REPO / "vendor" / "AlphaSAGE" / "src"
DEFAULT_CN_DATA = Path.home() / ".qlib" / "qlib_data" / "cn_data"
DEFAULT_SAVE = REPO / "data" / "baostock_tmp"
DEFAULT_EXPORT = REPO / "data" / "qlib_data" / "cn_data_rolling"

sys.path.insert(0, str(VENDOR_SRC))
from data_collection.fetch_baostock_data import DataManager  # noqa: E402


def _qlib_to_baostock(code: str) -> str:
    code = code.strip().upper()
    return f"{code[:2].lower()}.{code[2:]}"


def _csi300_codes(cn_data_path: Path) -> list[str]:
    path = cn_data_path / "instruments" / "csi300.txt"
    if not path.is_file():
        raise FileNotFoundError(f"csi300.txt not found at {path}")
    codes: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        codes.add(_qlib_to_baostock(line.split("\t")[0]))
    codes.update(["sh.000903", "sh.000300", "sh.000905", "sh.000852"])
    return sorted(codes)


class Csi300DataManager(DataManager):
    """Restrict universe to CSI300 constituents (+ indices)."""

    def _load_all_a_shares(self) -> None:
        cn_data = Path(self._qlib_path) if self._qlib_path else DEFAULT_CN_DATA
        codes = _csi300_codes(cn_data)
        self._all_a_shares = codes
        os.makedirs(self._save_path, exist_ok=True)
        with open(self._a_shares_list_path, "w") as f:
            f.write("\n".join(codes))
        print(f"CSI300-only mode: {len(codes)} symbols")


class ResilientDataManager(Csi300DataManager):
    """Resume partial downloads; skip baostock failures instead of aborting."""

    def _download_stock_data_job(self, code: str, data: pd.Series) -> None:
        out = f"{self._save_path}/k_data/{code}.pkl"
        if os.path.exists(out):
            return
        for attempt in range(3):
            try:
                super()._download_stock_data_job(code, data)
                return
            except Exception as exc:
                if attempt == 2:
                    print(f"WARN: skip {code} after 3 attempts: {exc}")
                else:
                    time.sleep(2 ** attempt)

    def _download_stock_data(self) -> None:
        print("Download stock data (resilient, skip existing)")
        os.makedirs(f"{self._save_path}/k_data", exist_ok=True)
        jobs = [
            dict(code=code, data=data)
            for code, data in self._basic_info.iterrows()
            if not os.path.exists(f"{self._save_path}/k_data/{code}.pkl")
        ]
        existing = len(list(Path(f"{self._save_path}/k_data").glob("*.pkl")))
        print(f"k_data: {existing} cached, {len(jobs)} remaining")
        if jobs:
            self._parallel_foreach(self._download_stock_data_job, jobs)


def _coverage_report(save_path: Path, export_path: Path) -> dict:
    k_dir = save_path / "k_data"
    pickles = list(k_dir.glob("*.pkl")) if k_dir.is_dir() else []
    mn = mx = None
    for p in pickles:
        df = pd.read_pickle(p)
        dmax, dmin = df.index.max(), df.index.min()
        mx = dmax if mx is None or dmax > mx else mx
        mn = dmin if mn is None or dmin < mn else mn
    cal_end = None
    cal_path = export_path / "calendars" / "day.txt"
    if cal_path.is_file():
        lines = cal_path.read_text().strip().splitlines()
        if lines:
            cal_end = lines[-1]
    return {
        "n_pickles": len(pickles),
        "pickle_min": str(mn) if mn is not None else None,
        "pickle_max": str(mx) if mx is not None else None,
        "calendar_end": cal_end,
        "export_path": str(export_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cn_data_rolling from baostock")
    parser.add_argument("--full", action="store_true", help="Fetch all A-shares")
    parser.add_argument("--cn-data", type=Path, default=DEFAULT_CN_DATA)
    parser.add_argument("--save-path", type=Path, default=DEFAULT_SAVE)
    parser.add_argument("--export-path", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--forward-adjust-date", default=None)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--use-cached-basic-info", action="store_true")
    parser.add_argument("--use-cached-adjust-factor", action="store_true")
    parser.add_argument(
        "--dump-only",
        action="store_true",
        help="Export csv + qlib dump from existing k_data pickles only",
    )
    args = parser.parse_args()

    forward_date = args.forward_adjust_date or str(datetime.date.today())
    print(f"Forward adjust date: {forward_date}")
    print(f"Base cn_data: {args.cn_data}")
    print(f"Save path: {args.save_path}")
    print(f"Export path: {args.export_path}")

    if args.full:
        cls = DataManager
    else:
        cls = ResilientDataManager if not args.dump_only else Csi300DataManager

    dm = cls(
        save_path=str(args.save_path),
        qlib_export_path=str(args.export_path),
        qlib_base_data_path=str(args.cn_data),
        forward_adjust_date=forward_date,
        max_workers=args.max_workers,
    )

    if args.dump_only:
        dm._basic_info = pd.read_csv(f"{args.save_path}/basic_info.csv", index_col=0)
        dm._adjust_factors = pd.read_csv(
            f"{args.save_path}/adjust_factors.csv", index_col=[0, 1]
        )
        dm._save_csv()
        dm._dump_qlib_data()
    else:
        dm.fetch_and_save_data(
            use_cached_basic_info=args.use_cached_basic_info,
            use_cached_adjust_factor=args.use_cached_adjust_factor,
        )

    report = _coverage_report(args.save_path, args.export_path)
    print("Coverage:", report)
    print(f"Done. qlib data at: {args.export_path}")


if __name__ == "__main__":
    main()
