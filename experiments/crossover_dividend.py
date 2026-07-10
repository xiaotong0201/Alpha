"""Crossover-dividend falsification experiment.

EvoAlpha's core hypothesis: the alpha search space has strong *building-block
reusability* (AutoAlpha's root-gene evidence), so recombining discovered
elites via same-depth crossover reaches high-value regions far more cheaply
than constructing expressions from scratch. If this "dividend" does not
exist, population machinery adds complexity for nothing and a bare
sequence-sampler (GFlowNet et al.) suffices.

Protocol (three matched-size cohorts of children):
  E  elite x elite     : same-depth crossover between top-K archive members
  R  random x random   : crossover between random *valid* expressions
                          (isolates "crossover mechanics" from "elite genes")
  S  scratch           : fresh random expressions matched to E's depth
                          distribution (the from-scratch baseline)

Report per cohort: |IC| quantiles, and for E/R the win rates vs parents.
Decision guide printed at the end:
  - median|IC|(E) >> median|IC|(S)  and  P(child > best parent) materially
    above the S-tail  => dividend exists, proceed with the ERL harness.
  - E ~ R ~ S                        => hypothesis falsified, stop and rethink.
  - E ~ R >> S                       => the operator (not elite genes) helps;
    population still useful but the story changes.

On synthetic data this validates the *pipeline*; the decision-grade run is on
real CSI300 data (see CLAUDE.md, Agent A wires the qlib adapter into --data).

Usage:
    python experiments/crossover_dividend.py --budget 8000 --topk 30 --pairs 400
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import warnings
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import Evaluator
from evoalpha.expr.ast import Expr, random_expr
from evoalpha.learners.base import RandomLearner
from evoalpha.population.genetic import crossover


def _q(a: List[float]) -> str:
    if not a:
        return "n/a"
    q = np.quantile(a, [0.25, 0.5, 0.75, 0.9])
    return (f"n={len(a):4d}  q25={q[0]:.4f}  med={q[1]:.4f}  "
            f"q75={q[2]:.4f}  q90={q[3]:.4f}")


def _abs_ic(ev: Evaluator, e: Expr) -> float:
    r = ev.evaluate(e)
    return abs(r.ic) if r.valid else 0.0


def crossover_cohort(parents: List[Tuple[Expr, float]], n_pairs: int,
                     ev: Evaluator, rng: random.Random, max_depth: int):
    """Sample parent pairs, produce children, return (child_ics, win_best,
    win_mean): win_* = fraction of children beating best/mean parent |IC|."""
    ics, wb, wm, tot = [], 0, 0, 0
    tries = 0
    while tot < n_pairs and tries < n_pairs * 20:
        tries += 1
        (ea, fa), (eb, fb) = rng.sample(parents, 2)
        pair = crossover(ea, eb, rng)
        if pair is None:
            continue
        for ch in pair:
            if ch.depth > max_depth:
                continue
            ic = _abs_ic(ev, ch)
            ics.append(ic)
            wb += int(ic > max(fa, fb))
            wm += int(ic > 0.5 * (fa + fb))
        tot += 1
    n = max(len(ics), 1)
    return ics, wb / n, wm / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=8000,
                    help="unique-eval budget for the elite-harvest GA phase")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--T", type=int, default=400)
    ap.add_argument("--N", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    panel = make_panel(T=args.T, N=args.N, seed=args.seed)
    ev = Evaluator(panel.X, panel.y)
    nf, feats = panel.X.shape[2], panel.feature_names
    print(f"oracle |IC| ~ {panel.oracle_ic:.4f}\n")

    # ---- Phase A: harvest elites with a pure-GA run under a budget --------
    cfg = EngineConfig(pop_size=120, n_generations=10 ** 9, pairs_per_gen=50,
                       max_depth=args.max_depth, seed=args.seed, verbose=False)
    eng = Engine(ev, RandomLearner(nf, feats, args.max_depth, args.seed),
                 feats, cfg)
    eng.initialize()
    while ev.n_evals < args.budget:
        eng.step()
    elites = sorted(eng.archive.members, key=lambda m: abs(m.result.ic),
                    reverse=True)[: args.topk]
    E_parents = [(m.expr, abs(m.result.ic)) for m in elites]
    print(f"phase A: {ev.n_evals} evals, {len(eng.archive.members)} elites; "
          f"top-{len(E_parents)} parent |IC| med="
          f"{np.median([f for _, f in E_parents]):.4f}")
    depth_dist = [e.depth for e, _ in E_parents]

    # ---- Phase B: three cohorts -------------------------------------------
    # E: elite x elite
    ics_E, wbE, wmE = crossover_cohort(E_parents, args.pairs, ev, rng,
                                       args.max_depth)
    # R: random-valid x random-valid (matched parent depth distribution)
    R_parents = []
    while len(R_parents) < max(2 * args.topk, 40):
        e = random_expr(rng.choice(depth_dist), nf, rng, feats)
        f = _abs_ic(ev, e)
        R_parents.append((e, f))
    ics_R, wbR, wmR = crossover_cohort(R_parents, args.pairs, ev, rng,
                                       args.max_depth)
    # S: from-scratch, depth-matched to E-children... use parent depth dist
    ics_S = [_abs_ic(ev, random_expr(rng.choice(depth_dist), nf, rng, feats))
             for _ in range(len(ics_E))]

    # ---- Report ------------------------------------------------------------
    print("\n=== child |IC| distributions ===")
    print(f"E  elite x elite   : {_q(ics_E)}   "
          f"P(beat best parent)={wbE:.3f}  P(beat mean parent)={wmE:.3f}")
    print(f"R  random x random : {_q(ics_R)}   "
          f"P(beat best parent)={wbR:.3f}  P(beat mean parent)={wmR:.3f}")
    print(f"S  scratch         : {_q(ics_S)}")

    medE, medR, medS = (float(np.median(x)) if x else 0.0
                        for x in (ics_E, ics_R, ics_S))
    print("\n=== verdict guide ===")
    print(f"dividend ratio  med(E)/med(S) = {medE / max(medS, 1e-9):.2f}   "
          f"operator-only ratio med(R)/med(S) = {medR / max(medS, 1e-9):.2f}")
    if medE > 1.5 * medS and medE > 1.2 * medR:
        print("-> dividend PRESENT: elite recombination reaches high-|IC| "
              "regions cheaply. Green light for the ERL harness.")
    elif medE > 1.5 * medS:
        print("-> operator effect dominates (E ~ R >> S): crossover helps "
              "but elite genes matter less than expected. Re-examine story.")
    else:
        print("-> dividend ABSENT on this panel: core hypothesis not "
              "supported here. On synthetic data treat as pipeline check; "
              "decision-grade verdict requires the CSI300 run.")


if __name__ == "__main__":
    main()
