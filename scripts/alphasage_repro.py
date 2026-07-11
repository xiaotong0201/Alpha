#!/usr/bin/env python3
"""AlphaSAGE E1 reproduction helper.

Attempts the vendor protocol where data permits; records blockers and partial
metrics. Does NOT modify vendor/AlphaSAGE in place.

Usage (from repo root):
    PYTHONPATH=. python scripts/alphasage_repro.py [--qlib-path PATH] [--out PATH]

If ``--out`` already contains a terminal E1 record from a full vendor run, the
script preserves it by default. Pass ``--overwrite-probe`` to replace it with a
fresh local probe.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Paper targets (CSI300, test period 2022-2024 per AlphaSAGE Table 1)
PAPER_TARGETS = {
    "ic": 0.079,
    "icir": 0.496,
    "ric": 0.094,
    "ricir": 0.583,
    "ret_sharpe": 1.71,
    "annual_return": 0.0762,
    "mdd": -0.173,
}
TOLERANCE = 0.20  # plus/minus 20% per E_guardrails


@dataclass
class ReproResult:
    status: str
    gate_verdict: str
    blockers: List[str]
    data: Dict[str, Any]
    protocol: Dict[str, Any]
    paper_targets: Dict[str, float]
    partial_metrics: Optional[Dict[str, Any]]
    stockdata_smoke: Dict[str, Any]
    timestamp: str


def _check_calendar(qlib_path: str) -> Dict[str, Any]:
    import qlib
    from qlib.config import REG_CN
    from qlib.data import D

    uri = os.path.expanduser(qlib_path)
    qlib.init(provider_uri=uri, region=REG_CN)
    cal = D.calendar()
    return {
        "path": uri,
        "start": str(cal[0].date()),
        "end": str(cal[-1].date()),
        "n_days": int(len(cal)),
    }


def _stockdata_smoke(qlib_path: str) -> Dict[str, Any]:
    """Try AlphaSAGE StockData on cn_data; expect failure on v1 bundle."""
    vendor = Path(__file__).resolve().parents[1] / "vendor" / "AlphaSAGE"
    if not vendor.is_dir():
        return {"ok": False, "error": f"vendor not found at {vendor}"}
    sys.path.insert(0, str(vendor / "src"))
    sys.path.insert(0, str(vendor))
    try:
        from src.alphagen_qlib.stock_data import StockData  # type: ignore

        StockData._qlib_initialized = False
        data = StockData(
            instrument="csi300",
            start_time="2010-01-01",
            end_time="2016-12-31",
            qlib_path=os.path.expanduser(qlib_path),
            device="cpu",
        )
        return {
            "ok": True,
            "n_days": data.n_days,
            "n_stocks": data.n_stocks,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
    finally:
        for p in (str(vendor / "src"), str(vendor)):
            if p in sys.path:
                sys.path.remove(p)


def _normalize_by_day(x: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score per day (AlphaSAGE normalize_by_day, numpy)."""
    out = x.copy()
    for t in range(x.shape[0]):
        row = x[t]
        m = np.isfinite(row)
        if m.sum() < 3:
            out[t] = np.nan
            continue
        mu = row[m].mean()
        sd = row[m].std()
        if sd < 1e-8:
            out[t, m] = 0.0
        else:
            out[t, m] = (row[m] - mu) / sd
        out[t, ~m] = np.nan
    return out


def _daily_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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
        corr = cov / (sa * sb + 1e-12)
    corr[cnt < 3] = np.nan
    return corr


def _daily_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    def _rank(x: np.ndarray) -> np.ndarray:
        out = np.full_like(x, np.nan)
        for t in range(x.shape[0]):
            row = x[t]
            m = np.isfinite(row)
            if m.sum() < 2:
                continue
            order = np.argsort(row[m])
            ranks = np.empty(m.sum(), dtype=float)
            ranks[order] = np.arange(m.sum(), dtype=float)
            out[t, m] = ranks
        return out

    return _daily_pearson(_rank(a), _rank(b))


def _top_quintile_ret(factor: np.ndarray, target: np.ndarray) -> np.ndarray:
    """AlphaSAGE batch_ret: mean forward return of top-20% names by factor."""
    rets = np.full(factor.shape[0], np.nan)
    for t in range(factor.shape[0]):
        f = factor[t]
        y = target[t]
        m = np.isfinite(f) & np.isfinite(y)
        if m.sum() < 5:
            continue
        fv, yv = f[m], y[m]
        k = max(1, int(m.sum() * 0.2))
        top = np.argpartition(fv, -k)[-k:]
        rets[t] = yv[top].mean()
    return rets


def _sharpe(daily_ret: np.ndarray) -> float:
    r = daily_ret[np.isfinite(daily_ret)]
    if len(r) < 2:
        return float("nan")
    sd = r.std()
    if sd < 1e-8:
        return 0.0
    return float(r.mean() / sd * np.sqrt(252))


def _metrics(factor: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    ic_s = _daily_pearson(factor, target)
    ric_s = _daily_spearman(factor, target)
    ret_s = _top_quintile_ret(factor, target)
    ic_s = np.where(np.isfinite(ic_s), ic_s, 0.0)
    ric_s = np.where(np.isfinite(ric_s), ric_s, 0.0)
    ic_mean = float(ic_s.mean())
    ic_std = float(ic_s.std()) if ic_s.std() > 1e-6 else 1.0
    ric_mean = float(ric_s.mean())
    ric_std = float(ric_s.std()) if ric_s.std() > 1e-6 else 1.0
    return {
        "ic": ic_mean,
        "icir": ic_mean / ic_std,
        "ric": ric_mean,
        "ricir": ric_mean / ric_std,
        "ret_sharpe": _sharpe(ret_s),
    }


def _partial_repro(qlib_path: str) -> Dict[str, Any]:
    """Protocol smoke test on available cn_data with shifted splits.

    Paper uses train_end_year=2020 -> test 2022-2024. cn_data v1 ends 2020-09,
    so we use train_end_year=2016 -> test 2018-2020-09 (max overlap with
    train_gfn.py in-vendor monitoring window).
    """
    from evoalpha.data.qlib_adapter import DataConfig, load_splits

    cfg = DataConfig(
        provider_uri=qlib_path,
        start="2010-01-01",
        end="2020-09-25",
        train_end="2016-12-31",
        valid_end="2017-12-31",
        horizon=20,
    )
    splits = load_splits(cfg, use_cache=True)

    close_idx = cfg.feature_names.index("close")
    test = splits.test
    close = test.X[:, :, close_idx]
    # 20-day forward return target (AlphaSAGE: Ref(close,-20)/close - 1)
    target = test.y.copy()

    # Simple baseline factors (NOT AlphaSAGE-mined; protocol validation only)
    def _delta(x: np.ndarray, d: int) -> np.ndarray:
        out = np.full_like(x, np.nan)
        out[d:] = x[d:] - x[:-d]
        return out

    baselines = {
        "neg_mom5": -_delta(close, 5) / (close + 1e-12),
        "neg_mom20": -_delta(close, 20) / (close + 1e-12),
    }

    # Rolling vol proxy (20d std of daily returns)
    ret1 = _delta(close, 1) / (np.roll(close, 1, axis=0) + 1e-12)
    ret1[:1] = np.nan
    vol20 = np.full_like(close, np.nan)
    for t in range(20, close.shape[0]):
        vol20[t] = np.nanstd(ret1[t - 19 : t + 1], axis=0)
    baselines["low_vol20"] = -_normalize_by_day(vol20)

    results = {}
    for name, raw in baselines.items():
        fac = _normalize_by_day(raw)
        results[name] = _metrics(fac, target)

    return {
        "split_note": "train<=2016, valid=2017, test=2018-2020-09 (shifted; NOT paper test)",
        "test_period": f"{test.dates[0]}..{test.dates[-1]}",
        "test_days": int(test.X.shape[0]),
        "n_stocks": int(test.X.shape[1]),
        "baselines": results,
        "disclaimer": (
            "Baselines are hand-crafted factors for pipeline validation only. "
            "AlphaSAGE GFN pool was NOT trained (requires cn_data_rolling + GPU hours)."
        ),
    }


def run(qlib_path: str) -> ReproResult:
    blockers: List[str] = []

    cal = _check_calendar(qlib_path)
    cal_end = cal["end"]

    # Paper protocol date requirements (train_end_year=2020)
    paper_test_start = "2022-01-01"
    paper_test_end = "2024-12-31"
    if cal_end < paper_test_end:
        blockers.append(
            f"cn_data ends {cal_end}; paper test window is {paper_test_start}..{paper_test_end}. "
            "Full IC/SR gate cannot run on cn_data v1."
        )

    rolling_path = os.path.expanduser("~/data/qlib_data/cn_data_rolling")
    if not os.path.isdir(rolling_path):
        blockers.append(
            "AlphaSAGE expects cn_data_rolling (baostock-built, forward-adjusted). "
            f"Not found at {rolling_path}. Standard cn_data is a different bundle."
        )

    stockdata = _stockdata_smoke(qlib_path)
    if not stockdata.get("ok"):
        blockers.append(
            "AlphaSAGE StockData fails on available qlib bundle: "
            + str(stockdata.get("error", "unknown"))[:200]
        )

    partial: Optional[Dict[str, Any]] = None
    try:
        partial = _partial_repro(qlib_path)
    except Exception as exc:
        blockers.append(f"Partial repro failed: {exc}")

    # Gate verdict. Calendar / StockData readiness is necessary but not
    # sufficient: E1 only passes after a full vendor Stage 1 + Stage 2 run
    # reaches the paper IC/SR tolerance band.
    if blockers:
        gate = "BLOCKED - insufficient data / vendor loader incompatibility"
        status = "inconclusive"
    else:
        gate = (
            "PENDING - data and vendor loader smoke passed; full AlphaSAGE "
            "Stage 1 + Stage 2 metrics are required for the E1 decision gate"
        )
        status = "pending"

    protocol = {
        "stage1_train": {
            "script": "vendor/AlphaSAGE/train_gfn.py",
            "seed": 0,
            "instrument": "csi300",
            "pool_capacity": 50,
            "n_episodes": 10000,
            "encoder_type": "gnn",
            "paper_train_data": "2010-01-01 .. 2020-12-31",
            "paper_validation": "2021-01-01 .. 2021-12-31",
            "vendor_default_train_data": "2010-01-01 .. 2016-12-31",
            "vendor_default_monitor": "2018-01-01 .. 2020-12-31",
            "paper_aligned_rerun": (
                "scripts/run_e1_paper_remote.sh patches the remote vendor copy "
                "to paper_train_data/paper_validation"
            ),
            "qlib_path": "cn_data_rolling (NOT cn_data v1)",
        },
        "stage2_eval": {
            "script": "vendor/AlphaSAGE/run_adaptive_combination.py",
            "train_end_year": 2020,
            "valid": "2021",
            "test": "2022-2024",
            "label_days": 20,
            "threshold_ric": 0.015,
            "threshold_ricir": 0.15,
            "n_factors": 20,
            "window": "inf",
        },
        "tolerance": f"+/-{int(TOLERANCE * 100)}% on IC and ret_sharpe",
    }

    return ReproResult(
        status=status,
        gate_verdict=gate,
        blockers=blockers,
        data={
            "cn_data_calendar": cal,
            "paper_test_window": f"{paper_test_start}..{paper_test_end}",
            "available_vs_required": (
                f"Have data through {cal_end}; need through {paper_test_end}"
            ),
        },
        protocol=protocol,
        paper_targets=PAPER_TARGETS,
        partial_metrics=partial,
        stockdata_smoke=stockdata,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


def _terminal_e1_record(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    status = str(data.get("status", "")).lower()
    if status not in {"pass", "fail"}:
        return False
    if "e1_metrics" in data or "pdm_run" in data:
        return True
    verdict = str(data.get("gate_verdict", "")).lower()
    return "pass" in verdict or "fail" in verdict


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaSAGE E1 reproduction probe")
    parser.add_argument(
        "--qlib-path",
        default="~/.qlib/qlib_data/cn_data",
        help="qlib provider_uri (default: cn_data v1)",
    )
    parser.add_argument(
        "--out",
        default="docs/alphasage_repro_results.json",
        help="JSON results path (relative to repo root)",
    )
    parser.add_argument(
        "--overwrite-probe",
        action="store_true",
        help="overwrite an existing terminal E1 result with a fresh local probe",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    out_path = repo / args.out
    existing = _read_json(out_path) if out_path.exists() else None
    if existing is not None and _terminal_e1_record(existing) and not args.overwrite_probe:
        print(json.dumps(existing, indent=2))
        print(
            f"\nPreserved terminal E1 record at {out_path}. "
            "Use --overwrite-probe to replace it with a local probe."
        )
        return

    result = run(args.qlib_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(result), indent=2))
    print(json.dumps(asdict(result), indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
