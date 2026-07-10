"""Smoke experiment: pure-GA harness (RandomLearner) on the synthetic panel.

Validates the full pipeline and produces the *efficiency curve*
(unique evaluations -> best archive |IC|), which is the primary axis on
which learner plugins will later be compared at matched budget.

Usage:
    python experiments/run_ga_synthetic.py --gens 60 --pop 150 --out runs/ga.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import Evaluator
from evoalpha.learners.base import RandomLearner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--pop", type=int, default=150)
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--T", type=int, default=400)
    ap.add_argument("--N", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/ga_synthetic.csv")
    args = ap.parse_args()

    panel = make_panel(T=args.T, N=args.N, seed=args.seed)
    print(f"panel T={args.T} N={args.N}  oracle |IC| ~ {panel.oracle_ic:.4f} "
          f"(upper reference of the planted signal)")

    ev = Evaluator(panel.X, panel.y)
    cfg = EngineConfig(pop_size=args.pop, n_generations=args.gens,
                       pairs_per_gen=args.pairs, max_depth=args.max_depth,
                       seed=args.seed, verbose=True)
    learner = RandomLearner(panel.X.shape[2], panel.feature_names,
                            max_depth=args.max_depth, seed=args.seed)
    eng = Engine(ev, learner, panel.feature_names, cfg)
    archive = eng.run()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "n_evals", "pop_best_ic", "pop_mean_ic",
                    "n_elites", "archive_best_ic", "mut_beats_parent",
                    "wall_time"])
        for L in eng.logs:
            w.writerow([L.generation, L.n_evals, f"{L.pop_best_ic:.5f}",
                        f"{L.pop_mean_ic:.5f}", L.n_elites,
                        f"{L.archive_best_ic:.5f}",
                        f"{L.mut_beats_parent:.4f}", f"{L.wall_time:.2f}"])
    print(f"\nefficiency curve -> {args.out}")

    st = archive.stats()
    print(f"\narchive: {st['n_elites']} elites | best |IC| {st['best_ic']:.4f}"
          f" | pairwise diversity {st['diversity']:.3f}"
          f" (oracle {panel.oracle_ic:.4f})")
    top = sorted(archive.members, key=lambda m: abs(m.result.ic),
                 reverse=True)[:5]
    print("top elites:")
    for m in top:
        print(f"  |IC|={abs(m.result.ic):.4f} stab={m.result.stability:.2f} "
              f"origin={m.origin:9s} {' '.join(m.expr.to_rpn())}")


if __name__ == "__main__":
    main()
