#!/usr/bin/env python3
"""Agent D matrix runner: {random,sil,gfn,qfr,llm} x {bare,+engine}.

Hard budget stop via ``Evaluator.n_evals``.  Artifacts under
``runs/<cell>/seed<N>/``.

Usage:
    python scripts/run_matrix.py --cell sil+engine --budget 30000 \\
        --data synthetic --seeds 0,1,2
    python scripts/run_matrix.py --cell gfn+bare --budget 30000 \\
        --data csi300 --seeds 0,1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore")
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from evoalpha.data.qlib_adapter import DataConfig, SplitPanels, load_splits
from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig, GenLog
from evoalpha.eval import metrics as M
from evoalpha.eval.reward import CompositeReward, Evaluator, RewardConfig
from evoalpha.expr.ast import Expr
from evoalpha.learners.base import RandomLearner, Trajectory
from evoalpha.population.population import Archive, Individual

LEARNERS = ("random", "sil", "gfn", "qfr", "llm")
MODES = ("bare", "engine")


def _parse_cell(cell: str) -> Tuple[str, str]:
    raw = cell.strip().lower().replace(" ", "")
    if "+" not in raw:
        raise ValueError(f"cell must be <learner>+<mode>, got {cell!r}")
    learner, mode = raw.split("+", 1)
    if mode in ("shell", "+engine"):
        mode = "engine"
    if learner not in LEARNERS:
        raise ValueError(f"unknown learner {learner!r}; choose from {LEARNERS}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    return learner, mode


def _engine_cfg(seed: int, max_depth: int = 5) -> EngineConfig:
    return EngineConfig(
        pop_size=150,
        n_generations=10_000,
        pairs_per_gen=60,
        max_depth=max_depth,
        seed=seed,
        verbose=False,
    )


def _make_learner(name: str, n_features: int, feature_names: Sequence[str],
                  seed: int, max_depth: int = 5):
    if name == "random":
        return RandomLearner(n_features, feature_names, max_depth=max_depth,
                             seed=seed)

    if name == "sil":
        from evoalpha.learners.self_imitation import SILConfig, SelfImitationLearner
        cfg = SILConfig(
            min_observations=40, train_batches=2, batch_size=32,
            top_quantile=0.15, reinforce=True, max_depth=max_depth,
        )
        return SelfImitationLearner(
            n_features, feature_names, max_depth=max_depth, seed=seed, cfg=cfg,
        )

    if name == "gfn":
        from evoalpha.learners.gflownet import GFNConfig, GFlowNetLearner
        cfg = GFNConfig(
            min_observations=40, train_batches=2, batch_size=32,
            ga_mix_frac=0.5, max_depth=max_depth,
        )
        return GFlowNetLearner(
            n_features, feature_names, max_depth=max_depth, seed=seed, cfg=cfg,
        )

    if name == "qfr":
        from evoalpha.learners.qfr import QFRConfig, QFRLearner
        cfg = QFRConfig(
            min_observations=40, train_batches=2, batch_size=32,
            top_quantile=0.15, max_depth=max_depth,
        )
        return QFRLearner(
            n_features, feature_names, max_depth=max_depth, seed=seed, cfg=cfg,
        )

    if name == "llm":
        from evoalpha.learners.llm_mutator import LLMConfig, LLMMutatorLearner
        cfg = LLMConfig(
            max_depth=max_depth,
            cache_dir=str(_ROOT / "runs" / ".llm_cache"),
            provider="offline",
        )
        return LLMMutatorLearner(
            n_features, feature_names, max_depth=max_depth, seed=seed, cfg=cfg,
        )

    raise ValueError(name)


def _load_data(data: str, config_path: str, seed: int
               ) -> Tuple[np.ndarray, np.ndarray, List[str],
                          Optional[SplitPanels], Optional[float]]:
    if data == "synthetic":
        panel = make_panel(T=400, N=80, seed=seed)
        return panel.X, panel.y, list(panel.feature_names), None, panel.oracle_ic

    if data in ("csi300", "real"):
        splits = load_splits(config_path=config_path, use_cache=True)
        tr = splits.train
        return tr.X, tr.y, list(tr.feature_names), splits, None

    raise ValueError(f"unknown --data {data!r}; use synthetic or csi300")


def _run_engine(learner, X, y, feature_names, budget: int, seed: int,
                max_depth: int = 5) -> Tuple[Engine, Archive]:
    ev = Evaluator(X, y, seed=seed)
    cfg = _engine_cfg(seed, max_depth)
    eng = Engine(ev, learner, feature_names, cfg)
    if not eng.pop.members:
        eng.initialize()
    stall = 0
    while ev.n_evals < budget and eng._gen < cfg.n_generations:
        before = ev.n_evals
        eng.step()
        stall = stall + 1 if ev.n_evals == before else 0
        if stall >= 50:
            break
    return eng, eng.archive


def _run_bare(learner, X, y, feature_names, budget: int, seed: int,
              max_depth: int = 5) -> Tuple[List[dict], Archive, int]:
    ev = Evaluator(X, y, seed=seed)
    reward = CompositeReward(RewardConfig())
    archive = Archive()
    logs: List[dict] = []
    gen = 0
    stall = 0
    batch_size = 12
    while ev.n_evals < budget and stall < 50:
        before = ev.n_evals
        batch: List[Trajectory] = []
        for e in learner.propose(batch_size):
            if e.depth > max_depth:
                continue
            res = ev.evaluate(e)
            r, comps = reward(res, archive, gen)
            archive.try_add(Individual(e, res, r, "bare"))
            batch.append(Trajectory(e, e.to_rpn(), r, comps, "bare", gen))
        learner.observe(batch)
        ars = archive.stats()
        extra: Dict[str, Any] = {}
        if hasattr(learner, "last_tb_loss"):
            extra["tb_loss"] = float(learner.last_tb_loss)
        logs.append({
            "generation": gen,
            "n_evals": ev.n_evals,
            "pop_best_ic": ars["best_ic"],
            "pop_mean_ic": ars["best_ic"],
            "n_elites": ars["n_elites"],
            "archive_best_ic": ars["best_ic"],
            "replaced": 0,
            "injected": len(batch),
            "mut_beats_parent": 0.0,
            "wall_time": 0.0,
            **extra,
        })
        gen += 1
        stall = stall + 1 if ev.n_evals == before else 0
    return logs, archive, ev.n_evals


def _genlog_rows(logs: Sequence) -> List[dict]:
    rows = []
    for L in logs:
        if isinstance(L, GenLog):
            rows.append(asdict(L))
        else:
            rows.append(dict(L))
    return rows


def _archive_rows(archive: Archive, valid_X: Optional[np.ndarray] = None,
                  valid_y: Optional[np.ndarray] = None) -> Tuple[List[dict], np.ndarray]:
    members = sorted(archive.members, key=lambda m: abs(m.result.ic), reverse=True)
    rows = []
    values = []
    for m in members:
        valid_ic = float("nan")
        if valid_X is not None and valid_y is not None:
            try:
                vv = m.expr.evaluate(valid_X)
                valid_ic = abs(M.ic(vv, valid_y))
            except Exception:
                valid_ic = float("nan")
        rows.append({
            "rpn": " ".join(m.expr.to_rpn()),
            "train_ic": m.result.ic,
            "train_rank_ic": m.result.rank_ic,
            "valid_ic": valid_ic,
            "stability": m.result.stability,
            "reward": m.reward,
            "origin": m.origin,
        })
        values.append(m.result.values)
    n = len(values)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            c = abs(M.mutual_corr(values[i], values[j]))
            corr[i, j] = corr[j, i] = c
    return rows, corr


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _write_curve(path: Path, logs: Sequence[dict]) -> None:
    _write_csv(
        path,
        ["generation", "n_evals", "archive_best_ic", "pop_best_ic",
         "n_elites", "mut_beats_parent", "injected"],
        [
            {
                "generation": r["generation"],
                "n_evals": r["n_evals"],
                "archive_best_ic": f"{r['archive_best_ic']:.6f}",
                "pop_best_ic": f"{r.get('pop_best_ic', r['archive_best_ic']):.6f}",
                "n_elites": r.get("n_elites", 0),
                "mut_beats_parent": f"{r.get('mut_beats_parent', 0.0):.4f}",
                "injected": r.get("injected", 0),
            }
            for r in logs
        ],
    )


def _write_corr_matrix(path: Path, corr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        for row in corr:
            w.writerow([f"{x:.4f}" for x in row])


def run_cell(cell: str, seed: int, budget: int, data: str,
             config_path: str, out_root: Path, max_depth: int = 5) -> Path:
    learner_name, mode = _parse_cell(cell)
    X, y, feature_names, splits, oracle_ic = _load_data(data, config_path, seed)
    learner = _make_learner(learner_name, X.shape[2], feature_names, seed,
                            max_depth=max_depth)

    t0 = time.time()
    if mode == "engine":
        eng, archive = _run_engine(learner, X, y, feature_names, budget, seed,
                                   max_depth=max_depth)
        logs = _genlog_rows(eng.logs)
        n_evals = eng.ev.n_evals
    else:
        logs, archive, n_evals = _run_bare(learner, X, y, feature_names, budget,
                                           seed, max_depth=max_depth)

    run_dir = out_root / cell / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_curve(run_dir / "curve.csv", logs)
    _write_csv(
        run_dir / "genlog.csv",
        ["generation", "n_evals", "pop_best_ic", "pop_mean_ic", "n_elites",
         "archive_best_ic", "replaced", "injected", "mut_beats_parent",
         "wall_time"],
        logs,
    )

    valid_X = splits.valid.X if splits is not None else None
    valid_y = splits.valid.y if splits is not None else None
    arch_rows, corr = _archive_rows(archive, valid_X, valid_y)
    _write_csv(
        run_dir / "archive.csv",
        ["rpn", "train_ic", "train_rank_ic", "valid_ic", "stability",
         "reward", "origin"],
        arch_rows,
    )
    _write_corr_matrix(run_dir / "corr_matrix.csv", corr)

    meta = {
        "cell": cell,
        "learner": learner_name,
        "mode": mode,
        "seed": seed,
        "budget": budget,
        "data": data,
        "config_path": config_path,
        "n_evals": n_evals,
        "n_elites": len(archive.members),
        "archive_best_ic": archive.stats()["best_ic"],
        "oracle_ic": oracle_ic,
        "wall_time_sec": time.time() - t0,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{cell} seed={seed}] evals={n_evals} elites={meta['n_elites']} "
          f"best_ic={meta['archive_best_ic']:.4f} -> {run_dir}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent D experiment matrix runner")
    ap.add_argument("--cell", type=str, required=True,
                    help="Matrix cell, e.g. sil+engine or gfn+bare")
    ap.add_argument("--budget", type=int, default=30_000)
    ap.add_argument("--data", type=str, default="synthetic",
                    choices=["synthetic", "csi300"])
    ap.add_argument("--config", type=str, default="configs/data_csi300.yaml")
    ap.add_argument("--seeds", type=str, default="0",
                    help="Comma-separated seeds, e.g. 0,1,2")
    ap.add_argument("--out", type=str, default="runs",
                    help="Output root (runs/<cell>/seed<N>/)")
    ap.add_argument("--max-depth", type=int, default=5)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_root = Path(args.out)
    cell = args.cell.strip().lower().replace(" ", "")

    print(f"matrix cell={cell} budget={args.budget} data={args.data} "
          f"seeds={seeds}")
    for seed in seeds:
        run_cell(cell, seed, args.budget, args.data, args.config,
                 out_root, max_depth=args.max_depth)


if __name__ == "__main__":
    main()
