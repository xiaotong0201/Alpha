"""Compare GFlowNetLearner vs RandomLearner; bare-GFN vs GFN+engine.

Usage:
    python experiments/run_gfn_synthetic.py --budget 30000 --seeds 0,1,2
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
from evoalpha.eval.reward import CompositeReward, Evaluator, RewardConfig
from evoalpha.learners.base import RandomLearner, Trajectory
from evoalpha.learners.gflownet import GFNConfig, GFlowNetLearner
from evoalpha.population.population import Archive, Individual


def run_engine(learner, panel, budget: int, seed: int):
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


def run_bare(learner, panel, budget: int, batch_size: int = 12):
    ev = Evaluator(panel.X, panel.y)
    reward = CompositeReward(RewardConfig())
    archive = Archive()
    logs = []
    gen = 0
    stall = 0
    while ev.n_evals < budget and stall < 50:
        before = ev.n_evals
        batch = []
        for e in learner.propose(batch_size):
            res = ev.evaluate(e)
            r, comps = reward(res, archive, gen)
            archive.try_add(Individual(e, res, r, "injected"))
            batch.append(Trajectory(e, e.to_rpn(), r, comps, "injected", gen))
        learner.observe(batch)
        ars = archive.stats()
        logs.append({
            "generation": gen,
            "n_evals": ev.n_evals,
            "archive_best_ic": ars["best_ic"],
            "tb_loss": learner.last_tb_loss,
        })
        gen += 1
        stall = stall + 1 if ev.n_evals == before else 0
    return logs


def evals_to_oracle(logs, oracle_ic: float, tol: float = 0.85):
    target = tol * oracle_ic
    for log in logs:
        ic = log["archive_best_ic"] if isinstance(log, dict) else log.archive_best_ic
        ne = log["n_evals"] if isinstance(log, dict) else log.n_evals
        if ic >= target:
            return ne
    return None


def gfn_cfg(**kw) -> GFNConfig:
    base = dict(
        min_observations=40, train_batches=2, batch_size=32,
        ga_mix_frac=0.5, max_depth=5,
    )
    base.update(kw)
    return GFNConfig(**base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=30_000)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--out", type=str, default="runs/gfn_synthetic.csv")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    rows = []
    gfn_hits, rnd_hits = [], []
    bare_hits, shell_hits = [], []

    for seed in seeds:
        panel = make_panel(T=400, N=80, seed=seed)
        cfg = gfn_cfg()

        gfn_shell = GFlowNetLearner(
            panel.X.shape[2], panel.feature_names, max_depth=5,
            seed=seed, cfg=cfg,
        )
        gfn_bare = GFlowNetLearner(
            panel.X.shape[2], panel.feature_names, max_depth=5,
            seed=seed + 1000, cfg=cfg,
        )
        rnd = RandomLearner(panel.X.shape[2], panel.feature_names,
                            max_depth=5, seed=seed)

        print(f"seed={seed} oracle_ic={panel.oracle_ic:.4f} - GFN+engine...")
        eng = run_engine(gfn_shell, panel, args.budget, seed)
        print(f"seed={seed} - bare GFN...")
        bare_logs = run_bare(gfn_bare, panel, args.budget)
        print(f"seed={seed} - Random...")
        eng_rnd = run_engine(rnd, panel, args.budget, seed)

        gfn_hit = evals_to_oracle(eng.logs, panel.oracle_ic)
        rnd_hit = evals_to_oracle(eng_rnd.logs, panel.oracle_ic)
        bare_hit = evals_to_oracle(bare_logs, panel.oracle_ic)
        gfn_hits.append(gfn_hit or args.budget)
        rnd_hits.append(rnd_hit or args.budget)
        bare_hits.append(bare_hit or args.budget)
        shell_hits.append(gfn_hit or args.budget)
        print(f"  GFN+engine: {gfn_hit}  bare-GFN: {bare_hit}  Random: {rnd_hit}")

        for L in eng.logs:
            rows.append(["gfn+engine", seed, L.generation, L.n_evals,
                         f"{L.archive_best_ic:.5f}", ""])
        for L in bare_logs:
            rows.append(["bare-gfn", seed, L["generation"], L["n_evals"],
                         f"{L['archive_best_ic']:.5f}",
                         f"{L['tb_loss']:.5f}"])
        for L in eng_rnd.logs:
            rows.append(["random", seed, L.generation, L.n_evals,
                         f"{L.archive_best_ic:.5f}", ""])

    med_gfn = float(np.median(gfn_hits))
    med_rnd = float(np.median(rnd_hits))
    med_bare = float(np.median(bare_hits))
    med_shell = float(np.median(shell_hits))
    print(f"\nMedian evals to 85% oracle:")
    print(f"  GFN+engine={med_shell:.0f}  bare-GFN={med_bare:.0f}  Random={med_rnd:.0f}")
    print(f"  GFN beats Random: {med_gfn < med_rnd}")
    print(f"  Shell vs bare (shell faster): {med_shell < med_bare}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "seed", "generation", "n_evals",
                    "archive_best_ic", "tb_loss"])
        w.writerows(rows)
    print(f"efficiency curves -> {args.out}")


if __name__ == "__main__":
    main()
