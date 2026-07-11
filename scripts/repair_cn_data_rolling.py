#!/usr/bin/env python3
"""Repair gaps in cn_data_rolling (missing basic_info / k_data pickles).

Targets CSI300 ever-members absent from the qlib dump. Does not modify vendor
code; reuses DataManager helpers from fetch_baostock_data.py.

Usage (from evoalpha root):
    PYTHONPATH=vendor/AlphaSAGE/src python scripts/repair_cn_data_rolling.py
    PYTHONPATH=vendor/AlphaSAGE/src python scripts/repair_cn_data_rolling.py --dry-run
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path
from typing import Iterable, Set

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
VENDOR_SRC = REPO / "vendor" / "AlphaSAGE" / "src"
DEFAULT_SAVE = REPO / "data" / "baostock_tmp"
DEFAULT_EXPORT = REPO / "data" / "qlib_data" / "cn_data_rolling"
DEFAULT_CN_DATA = Path.home() / ".qlib" / "qlib_data" / "cn_data"

sys.path.insert(0, str(VENDOR_SRC))
from data_collection.fetch_baostock_data import DataManager  # noqa: E402


def _qlib_codes(export_path: Path) -> Set[str]:
    feat = export_path / "features"
    if not feat.is_dir():
        return set()
    return {p.name[:2].upper() + p.name[2:8] for p in feat.iterdir()}


def _csi300_ever_members(cn_data_path: Path, start: str, end: str) -> Set[str]:
    path = cn_data_path / "instruments" / "csi300.txt"
    if not path.is_file():
        raise FileNotFoundError(f"csi300.txt not found at {path}")
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        code, s, e = line.split("\t")
        rows.append((code.upper(), pd.Timestamp(s), pd.Timestamp(e)))
    mem = pd.DataFrame(rows, columns=["code", "start", "end"])
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    return set(mem[(mem.start <= t1) & (mem.end >= t0)]["code"])


def _baostock_code(qlib_code: str) -> str:
    return f"{qlib_code[:2].lower()}.{qlib_code[2:]}"


def _missing_targets(
    export_path: Path,
    cn_data_path: Path,
    train_start: str,
    train_end: str,
) -> list[str]:
    ever = _csi300_ever_members(cn_data_path, train_start, train_end)
    dumped = _qlib_codes(export_path)
    return sorted(_baostock_code(c) for c in ever - dumped)


def _ensure_rows(dm: DataManager, codes: Iterable[str]) -> pd.DataFrame:
    path = Path(dm._save_path) / "basic_info.csv"
    if path.is_file():
        basic = pd.read_csv(path, index_col=0)
    else:
        basic = pd.DataFrame()
    pending = [c for c in codes if c not in basic.index]
    if not pending:
        return basic
    print(f"Fetching basic_info for {len(pending)} codes")
    dfs = dm._parallel_foreach(dm._fetch_basic_info_job, [dict(code=c) for c in pending])
    add = pd.concat(dfs).drop_duplicates(subset="code").set_index("code")
    basic = pd.concat([basic, add]).sort_index()
    basic = basic[~basic.index.duplicated(keep="last")]
    basic.to_csv(path)
    return basic


def _ensure_adjust_factors(dm: DataManager, basic: pd.DataFrame, codes: Iterable[str]) -> pd.DataFrame:
    path = Path(dm._save_path) / "adjust_factors.csv"
    if path.is_file():
        adj = pd.read_csv(path, index_col=[0, 1])
    else:
        adj = pd.DataFrame()

    def one_year_before_ipo(ipo: str) -> str:
        earliest = pd.Timestamp("1990-12-19")
        ts = pd.Timestamp(ipo) - pd.DateOffset(years=1)
        ts = earliest if earliest > ts else ts
        return ts.strftime("%Y-%m-%d")

    pending = [c for c in codes if c in basic.index]
    if not pending:
        return adj
    have = set(adj.index.get_level_values(0)) if not adj.empty else set()
    pending = [c for c in pending if c not in have]
    if not pending:
        return adj
    print(f"Fetching adjust_factors for {len(pending)} codes")
    jobs = [
        dict(code=c, start=one_year_before_ipo(basic.loc[c, "ipoDate"]))
        for c in pending
    ]
    dfs = dm._parallel_foreach(dm._fetch_adjust_factors_job, jobs)
    add = pd.concat([df for df in dfs if not df.empty]).set_index(["code", "dividOperateDate"])
    adj = pd.concat([adj, add])
    adj = adj[~adj.index.duplicated(keep="last")]
    adj.to_csv(path)
    return adj


def _download_k_data(dm: DataManager, basic: pd.DataFrame, codes: Iterable[str]) -> int:
    kdir = Path(dm._save_path) / "k_data"
    kdir.mkdir(parents=True, exist_ok=True)
    pending = [
        c for c in codes
        if c in basic.index and not (kdir / f"{c}.pkl").is_file()
    ]
    if not pending:
        return 0
    print(f"Downloading k_data for {len(pending)} codes")
    dm._parallel_foreach(
        dm._download_stock_data_job,
        [dict(code=c, data=basic.loc[c]) for c in pending],
    )
    return len(pending)


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair missing cn_data_rolling symbols")
    parser.add_argument("--cn-data", type=Path, default=DEFAULT_CN_DATA)
    parser.add_argument("--save-path", type=Path, default=DEFAULT_SAVE)
    parser.add_argument("--export-path", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--train-start", default="2010-01-01")
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--forward-adjust-date", default=None)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    targets = _missing_targets(
        args.export_path, args.cn_data, args.train_start, args.train_end
    )
    print(f"Missing CSI300 ever-members ({args.train_start}..{args.train_end}): {len(targets)}")
    if targets[:10]:
        print("  sample:", targets[:10])
    if args.dry_run or not targets:
        return

    forward_date = args.forward_adjust_date or str(datetime.date.today())
    dm = DataManager(
        save_path=str(args.save_path),
        qlib_export_path=str(args.export_path),
        qlib_base_data_path=str(args.cn_data),
        forward_adjust_date=forward_date,
        max_workers=args.max_workers,
    )
    dm._adjust_factors = pd.DataFrame()

    basic = _ensure_rows(dm, targets)
    fetched = [c for c in targets if c in basic.index]
    print(f"basic_info acquired: {len(fetched)}/{len(targets)}")
    if not fetched:
        print("No new basic_info rows; aborting before dump")
        return

    dm._basic_info = basic
    dm._adjust_factors = _ensure_adjust_factors(dm, basic, fetched)
    n_k = _download_k_data(dm, basic, fetched)
    print(f"k_data downloaded: {n_k}")

    dm._save_csv()
    # Avoid SameFileError when cn_data and export_path share instruments/.
    if Path(args.cn_data).resolve() != args.export_path.resolve():
        dm._dump_qlib_data()
    else:
        from data_collection.qlib_dump_bin import DumpDataAll  # noqa: E402
        import shutil

        DumpDataAll(
            csv_path=f"{args.save_path}/export",
            qlib_dir=str(args.export_path),
            max_workers=args.max_workers,
            exclude_fields="date,code",
            symbol_field_name="code",
        ).dump()
        cal = args.export_path / "calendars" / "day.txt"
        shutil.copy(cal, args.export_path / "calendars" / "day_future.txt")
        print("Skipped _fix_constituents (cn_data == export_path)")
    dumped = len(_qlib_codes(args.export_path))
    print(f"Done. feature dirs: {dumped}")


if __name__ == "__main__":
    main()
