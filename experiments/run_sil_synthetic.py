"""Compare SelfImitationLearner vs RandomLearner on synthetic panel.

Usage:
    python experiments/run_sil_synthetic.py --budget 30000 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import Evaluator
from evoalpha.learners.base import RandomLearner
from evoalpha.learners.self_imitation import SILConfig, SelfImitationLearner


def run_one(learner, panel, budget: int, seed: int):
    ev = Evaluator(panel.X, panel.y)
    cfg = EngineConfig(
        pop_size=150, n_generations=10_000, pairs_per_gen=60,
        max_depth=5, seed=seed, verbose=False,
    )
    eng = Engine(ev, learner, panel.feature_names, cfg)
    if not eng.pop.members:
        eng.initialize()
    stall = 0
    while ev.n_evals < budget and stall < 50:
        before = ev.n_evals
        eng.step()
        stall = stall + 1 if ev.n_evals == before else 0
    return eng


def evals_to_oracle(logs, oracle_ic: float, tol: float = 0.85):
    target = tol * oracle_ic
    for log in logs:
        if log.archive_best_ic >= target:
            return log.n_evals
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=30_000)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--out", type=str, default="runs/sil_vs_random.csv")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    rows = []
    sil_hits, rnd_hits = [], []

    for seed in seeds:
        panel = make_panel(T=400, N=80, seed=seed)
        sil_cfg = SILConfig(
            min_observations=40, train_batches=2, batch_size=32,
            top_quantile=0.15, reinforce=True, max_depth=5,
        )
        sil = SelfImitationLearner(
            panel.X.shape[2], panel.feature_names, max_depth=5,
            seed=seed, cfg=sil_cfg,
        )
        rnd = RandomLearner(panel.X.shape[2], panel.feature_names,
                            max_depth=5, seed=seed)

        print(f"seed={seed} oracle_ic={panel.oracle_ic:.4f} - running SIL...")
        eng_sil = run_one(sil, panel, args.budget, seed)
        print(f"seed={seed} - running Random...")
        eng_rnd = run_one(rnd, panel, args.budget, seed)

        sil_hit = evals_to_oracle(eng_sil.logs, panel.oracle_ic)
        rnd_hit = evals_to_oracle(eng_rnd.logs, panel.oracle_ic)
        sil_hits.append(sil_hit or args.budget)
        rnd_hits.append(rnd_hit or args.budget)
        print(f"  SIL evals-to-oracle: {sil_hit}  Random: {rnd_hit}")

        for L in eng_sil.logs:
            rows.append(["sil", seed, L.generation, L.n_evals,
                         f"{L.archive_best_ic:.5f}"])
        for L in eng_rnd.logs:
            rows.append(["random", seed, L.generation, L.n_evals,
                         f"{L.archive_best_ic:.5f}"])

    med_sil = float(np.median(sil_hits))
    med_rnd = float(np.median(rnd_hits))
    print(f"\nMedian evals to 85% oracle: SIL={med_sil:.0f}  Random={med_rnd:.0f}")
    print(f"SIL faster: {med_sil < med_rnd}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["learner", "seed", "generation", "n_evals", "archive_best_ic"])
        w.writerows(rows)
    print(f"efficiency curves -> {args.out}")


if __name__ == "__main__":
    main()
