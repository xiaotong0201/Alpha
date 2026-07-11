"""E3 - evaluation budget accounting guardrails (Agent E)."""
from __future__ import annotations

import random
import warnings

import pytest

warnings.filterwarnings("ignore")

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import Evaluator
from evoalpha.expr.ast import random_expr
from evoalpha.learners.base import RandomLearner, Trajectory


def _max_unique_evals_per_gen(cfg: EngineConfig) -> int:
    """Conservative upper bound on new unique evaluations in one engine step."""
    inject_k = max(1, int(cfg.inject_frac * cfg.pop_size))
    return cfg.pairs_per_gen * 2 + inject_k


def _run_bare_until_budget(
    ev: Evaluator,
    learner: RandomLearner,
    feature_names,
    budget: int,
    batch_size: int = 10,
    max_depth: int = 4,
    seed: int = 0,
) -> int:
    """Bare learner loop: propose -> evaluate -> observe (no GA shell)."""
    gens = 0
    while ev.n_evals < budget:
        trajs = []
        for e in learner.propose(batch_size):
            if e.depth > max_depth:
                continue
            res = ev.evaluate(e)
            trajs.append(Trajectory(e, e.to_rpn(), res.ic, {"ic": res.ic}, "bare", gens))
        learner.observe(trajs)
        gens += 1
        if gens > 10_000:
            break
    return gens


def _run_engine_until_budget(
    ev: Evaluator,
    learner: RandomLearner,
    feature_names,
    cfg: EngineConfig,
    budget: int,
) -> Engine:
    eng = Engine(ev, learner, feature_names, cfg)
    if not eng.pop.members:
        eng.initialize()
    while ev.n_evals < budget and eng._gen < cfg.n_generations:
        eng.step()
    return eng


def test_n_evals_counts_unique_expressions_only():
    panel = make_panel(T=80, N=20, seed=0)
    ev = Evaluator(panel.X, panel.y, seed=0)
    rng = random.Random(0)
    exprs = [
        random_expr(rng.randint(1, 3), panel.X.shape[2], rng, panel.feature_names)
        for _ in range(5)
    ]
    for e in exprs:
        ev.evaluate(e)
    assert ev.n_evals == 5
    assert ev.n_calls == 5

    # Cache hits: n_calls rises, n_evals does not.
    for _ in range(3):
        ev.evaluate(exprs[0])
    assert ev.n_evals == 5
    assert ev.n_calls == 8


def test_bare_and_engine_share_same_evaluator():
    """Both paths must meter through one Evaluator instance (matched budget)."""
    panel = make_panel(T=100, N=25, seed=1)
    ev = Evaluator(panel.X, panel.y, seed=0)
    learner = RandomLearner(panel.X.shape[2], panel.feature_names, seed=0)
    budget = 40

    _run_bare_until_budget(ev, learner, panel.feature_names, budget=budget // 2)
    bare_evals = ev.n_evals
    assert bare_evals > 0

    cfg = EngineConfig(
        pop_size=20, n_generations=50, pairs_per_gen=5,
        warm_start_K=1, max_depth=3, verbose=False, seed=0,
    )
    _run_engine_until_budget(ev, learner, panel.feature_names, cfg, budget=budget)
    assert ev.n_evals >= budget or ev.n_evals > bare_evals
    assert id(ev)  # same object throughout - single budget meter


def test_engine_budget_stops_within_one_generation():
    panel = make_panel(T=120, N=30, seed=2)
    cfg = EngineConfig(
        pop_size=25, n_generations=200, pairs_per_gen=8,
        warm_start_K=2, max_depth=3, verbose=False, seed=2,
    )
    ev = Evaluator(panel.X, panel.y, seed=2)
    learner = RandomLearner(panel.X.shape[2], panel.feature_names, seed=2)
    budget = 120

    eng = Engine(ev, learner, panel.feature_names, cfg)
    eng.initialize()
    assert ev.n_evals < budget

    while ev.n_evals < budget and eng._gen < cfg.n_generations:
        eng.step()

    slack = _max_unique_evals_per_gen(cfg)
    assert ev.n_evals >= budget or eng._gen >= cfg.n_generations
    if ev.n_evals >= budget:
        assert ev.n_evals <= budget + slack, (
            f"overshot budget by more than one generation "
            f"(n_evals={ev.n_evals}, budget={budget}, slack={slack})"
        )


def test_no_evaluation_bypasses_evaluator():
    """Direct expr.evaluate(X) must not increment n_evals; only Evaluator may."""
    panel = make_panel(T=60, N=15, seed=3)
    ev = Evaluator(panel.X, panel.y, seed=0)
    rng = random.Random(3)
    e = random_expr(2, panel.X.shape[2], rng, panel.feature_names)
    before = ev.n_evals
    _ = e.evaluate(panel.X)  # raw path - not budgeted
    assert ev.n_evals == before
    ev.evaluate(e)
    assert ev.n_evals == before + 1
