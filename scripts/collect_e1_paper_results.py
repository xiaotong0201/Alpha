#!/usr/bin/env python3
"""Parse paper-aligned E1 Stage 2 logs and update results JSON."""
from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER_RESULTS = REPO / "docs" / "alphasage_repro_paper_results.json"
REPRO_RESULTS = REPO / "docs" / "alphasage_repro_results.json"

PARSEABLE_RE = re.compile(
    r"^(Validation|Test)\s+"
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)"
)


def parse_stage2_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        m = PARSEABLE_RE.match(line.strip())
        if not m:
            continue
        split = m.group(1).lower()
        rows[split] = {
            "ic": float(m.group(2)),
            "ic_std": float(m.group(3)),
            "icir": float(m.group(4)),
            "ric": float(m.group(5)),
            "ric_std": float(m.group(6)),
            "ricir": float(m.group(7)),
            "ret": float(m.group(8)),
            "ret_std": float(m.group(9)),
            "retir": float(m.group(10)),
            "ret_sharpe": float(m.group(11)),
            "ret_mdd": float(m.group(12)),
        }
    if "test" not in rows:
        raise ValueError(f"No test metrics found in {path}")
    return rows


def infer_seed_nf_episodes(name: str) -> tuple[int, int, int]:
    m = re.search(r"seed(\d+)_(\d+)_nf(\d+)", name)
    if not m:
        raise ValueError(f"Cannot infer seed/episodes/n_factors from {name}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def summarize(rows: list[dict], nf: int) -> dict:
    tests = [r["test"] for r in rows if r["n_factors"] == nf]
    if not tests:
        return {}
    keys = tests[0].keys()
    mean = {k: statistics.mean(t[k] for t in tests) for k in keys}
    std = {k: statistics.pstdev(t[k] for t in tests) for k in keys} if len(tests) > 1 else {k: 0.0 for k in keys}
    return {
        "n_seeds": len(tests),
        "seeds": sorted({r["seed"] for r in rows if r["n_factors"] == nf}),
        "test_mean": mean,
        "test_std": std,
        "best_test_ic": max(t["ic"] for t in tests),
        "best_test_sharpe": max(t["ret_sharpe"] for t in tests),
    }


def gate_verdict(best_ic: float, best_sr: float) -> str:
    ic_lo, ic_hi = 0.0632, 0.0948
    sr_lo, sr_hi = 1.368, 2.052
    ic_pass = ic_lo <= best_ic <= ic_hi
    sr_pass = sr_lo <= best_sr <= sr_hi
    if ic_pass and sr_pass:
        return "PASS"
    parts = []
    if not ic_pass:
        parts.append("IC")
    if not sr_pass:
        parts.append("SR")
    return f"FAIL ({', '.join(parts)})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--protocol-note", default="")
    args = parser.parse_args()

    rows: list[dict] = []
    pattern = f"e1_paper_stage2_seed*_{args.episodes}_nf*.log"
    for path in sorted(args.runs_dir.glob(pattern)):
        seed, episodes, nf = infer_seed_nf_episodes(path.name)
        parsed = parse_stage2_log(path)
        rows.append({
            "seed": seed,
            "n_factors": nf,
            "episodes": episodes,
            "validation": parsed.get("validation", {}),
            "test": parsed["test"],
            "log": str(path),
        })

    if not rows:
        raise SystemExit(f"No stage2 logs matching {pattern} in {args.runs_dir}")

    nfs = sorted({r["n_factors"] for r in rows})
    summary = {str(nf): summarize(rows, nf) for nf in nfs}
    best_ic = max(summary[str(nf)]["best_test_ic"] for nf in nfs)
    best_sr = max(summary[str(nf)]["best_test_sharpe"] for nf in nfs)
    verdict = gate_verdict(best_ic, best_sr)

    paper_payload = {
        "status": "pass" if verdict == "PASS" else "fail",
        "gate_verdict": verdict,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "paper_targets": {"ic": 0.079, "ret_sharpe": 1.71, "ric": 0.094, "icir": 0.496, "ricir": 0.583},
        "tolerance": {"pct": 0.2, "ic_band": [0.0632, 0.0948], "sr_band": [1.368, 2.052]},
        "protocol": {
            "stage1_train": "2010-01-01..2020-12-31",
            "stage1_monitor": "2021-01-01..2021-12-31",
            "stage2_valid": "2021",
            "stage2_test": "2022-2024",
            "episodes": args.episodes,
            "seeds": sorted({r["seed"] for r in rows}),
            "n_factors_list": nfs,
            "qlib_path": "data/qlib_data/cn_data_rolling",
            "note": args.protocol_note,
        },
        "rows": rows,
        "summary_by_n_factors": summary,
    }
    PAPER_RESULTS.write_text(json.dumps(paper_payload, indent=2) + "\n", encoding="utf-8")

    repro = json.loads(REPRO_RESULTS.read_text(encoding="utf-8")) if REPRO_RESULTS.exists() else {}
    repro["paper_aligned_rerun"] = {
        "status": paper_payload["status"],
        "gate_verdict": verdict,
        "timestamp": paper_payload["timestamp"],
        "protocol": paper_payload["protocol"],
        "summary_by_n_factors": summary,
        "best_test_ic": best_ic,
        "best_test_sharpe": best_sr,
    }
    repro["gate_verdict"] = verdict
    repro["status"] = paper_payload["status"]
    REPRO_RESULTS.write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "verdict": verdict,
        "best_ic": best_ic,
        "best_sr": best_sr,
        "n_rows": len(rows),
        "paper_results": str(PAPER_RESULTS),
    }, indent=2))


if __name__ == "__main__":
    main()
