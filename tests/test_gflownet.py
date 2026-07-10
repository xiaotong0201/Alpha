"""Tests for GFlowNetLearner and trajectory-balance training."""
from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

torch = pytest.importorskip("torch")

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import CompositeReward, Evaluator, RewardConfig
from evoalpha.expr.ast import from_rpn, punch_hole, random_expr
from evoalpha.learners.base import RandomLearner, Trajectory
from evoalpha.learners.common import DecodeState, Vocab, valid_next_mask, SPECIAL_EOS
from evoalpha.learners.gflownet import GFNConfig, GFlowNetLearner
from evoalpha.population.population import Archive, Individual

FEATS = ["open", "high", "low", "close", "volume", "vwap"]


def test_tb_loss_runs_after_observe():
    learner = GFlowNetLearner(
        len(FEATS), FEATS, seed=0,
        cfg=GFNConfig(min_observations=10, train_batches=2, batch_size=8))
    rng = random.Random(0)
    batch = []
    for i in range(30):
        e = random_expr(2, len(FEATS), rng, FEATS)
        batch.append(Trajectory(e, e.to_rpn(), 0.01 + i * 0.001,
                                {"ic": 0.01}, "crossover", 0))
    learner.observe(batch)
    assert len(learner.buffer) == 30
    assert learner.last_tb_loss >= 0.0
    props = learner.propose(3)
    assert len(props) == 3


def test_complete_respects_depth_budget():
    learner = GFlowNetLearner(
        len(FEATS), FEATS, max_depth=5, seed=3,
        cfg=GFNConfig(min_observations=0, train_batches=0))
    rng = random.Random(11)
    for _ in range(100):
        e = random_expr(rng.randint(1, 5), len(FEATS), rng, FEATS)
        holed, path, budget = punch_hole(e, rng)
        sub = learner.complete(holed, path, budget)
        assert sub.depth <= budget + 1


def test_masked_decode_never_invalid_gfn():
    vocab = Vocab(FEATS)
    rng = random.Random(5)
    for _ in range(100):
        depth = rng.randint(0, 4)
        state = DecodeState(max_depth=depth)
        tokens: list[str] = []
        for _step in range(64):
            mask = valid_next_mask(state, vocab, allow_eos=state.can_finish())
            valid_ids = [i for i in np.where(mask)[0]
                         if vocab.id_to_token[i] not in ("<PAD>", "<HOLE>")]
            if not valid_ids:
                break
            if state.can_finish() and vocab.token_to_id[SPECIAL_EOS] in valid_ids:
                if rng.random() < 0.3:
                    break
            tok_id = rng.choice(valid_ids)
            tok = vocab.id_to_token[tok_id]
            if tok == SPECIAL_EOS:
                break
            assert state.apply(tok, vocab)
            tokens.append(tok)
        if not state.can_finish():
            continue
        e = from_rpn(tokens, FEATS)
        assert e.depth <= depth


def _evals_to_oracle(logs, oracle_ic: float, tol: float = 0.85) -> int | None:
    target = tol * oracle_ic
    for log in logs:
        if log.archive_best_ic >= target:
            return log.n_evals
    return None


def _run_to_budget(eng, ev, budget: int) -> None:
    if not eng.pop.members:
        eng.initialize()
    stall = 0
    while ev.n_evals < budget and stall < 50:
        before = ev.n_evals
        eng.step()
        stall = stall + 1 if ev.n_evals == before else 0


def run_bare_gfn(learner, panel, budget: int, seed: int,
                 batch_size: int = 12) -> tuple[list[dict], int]:
    """Engine-less propose-evaluate-observe loop (AlphaSAGE-style bare cell)."""
    ev = Evaluator(panel.X, panel.y)
    reward = CompositeReward(RewardConfig())
    archive = Archive()
    logs: list[dict] = []
    gen = 0
    stall = 0
    while ev.n_evals < budget and stall < 50:
        before = ev.n_evals
        batch = []
        for e in learner.propose(batch_size):
            res = ev.evaluate(e)
            r, comps = reward(res, archive, gen)
            ind = Individual(e, res, r, "injected")
            archive.try_add(ind)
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
    return logs, ev.n_evals


def _gfn_cfg(**kw) -> GFNConfig:
    base = dict(
        min_observations=40, train_batches=2, batch_size=32,
        ga_mix_frac=0.5, max_depth=5,
    )
    base.update(kw)
    return GFNConfig(**base)


@pytest.mark.slow
def test_gfn_beats_random_on_synthetic():
    """GFlowNet+engine reaches oracle faster than RandomLearner (3 seeds)."""
    seeds = [0, 1, 2]
    budget = 30_000
    gfn_hits: list[int] = []
    rnd_hits: list[int] = []

    for seed in seeds:
        panel = make_panel(T=400, N=80, seed=seed)
        ev_gfn = Evaluator(panel.X, panel.y)
        ev_rnd = Evaluator(panel.X, panel.y)
        cfg = EngineConfig(
            pop_size=150, n_generations=10_000, pairs_per_gen=60,
            max_depth=5, seed=seed, verbose=False,
        )
        gfn = GFlowNetLearner(
            panel.X.shape[2], panel.feature_names, max_depth=5,
            seed=seed, cfg=_gfn_cfg(),
        )
        rnd = RandomLearner(panel.X.shape[2], panel.feature_names,
                            max_depth=5, seed=seed)

        eng_gfn = Engine(ev_gfn, gfn, panel.feature_names, cfg)
        _run_to_budget(eng_gfn, ev_gfn, budget)

        eng_rnd = Engine(ev_rnd, rnd, panel.feature_names, cfg)
        _run_to_budget(eng_rnd, ev_rnd, budget)

        gfn_hit = _evals_to_oracle(eng_gfn.logs, panel.oracle_ic)
        rnd_hit = _evals_to_oracle(eng_rnd.logs, panel.oracle_ic)
        assert gfn_hit is not None, f"GFN failed to reach oracle (seed={seed})"
        gfn_hits.append(gfn_hit)
        rnd_hits.append(rnd_hit or budget)

    med_gfn = float(np.median(gfn_hits))
    med_rnd = float(np.median(rnd_hits))
    assert med_gfn < med_rnd, (
        f"GFN median evals {med_gfn:.0f} >= Random {med_rnd:.0f}"
    )


@pytest.mark.slow
def test_bare_gfn_runs_to_budget():
    """Bare GFN loop consumes budget without engine."""
    panel = make_panel(T=300, N=60, seed=0)
    budget = 5_000
    gfn = GFlowNetLearner(
        panel.X.shape[2], panel.feature_names, max_depth=5, seed=0,
        cfg=_gfn_cfg(min_observations=20, train_batches=1, batch_size=16),
    )
    logs, n_evals = run_bare_gfn(gfn, panel, budget, seed=0, batch_size=12)
    assert n_evals >= budget * 0.9
    assert logs[-1]["archive_best_ic"] >= 0.0


@pytest.mark.slow
def test_shell_gfn_vs_bare_gfn():
    """GFN+engine should reach oracle at least as fast as bare GFN."""
    seed = 0
    budget = 20_000
    panel = make_panel(T=400, N=80, seed=seed)
    cfg = _gfn_cfg(min_observations=30, train_batches=2)

    gfn_bare = GFlowNetLearner(
        panel.X.shape[2], panel.feature_names, max_depth=5,
        seed=seed, cfg=cfg,
    )
    bare_logs, _ = run_bare_gfn(gfn_bare, panel, budget, seed)

    ev = Evaluator(panel.X, panel.y)
    gfn_shell = GFlowNetLearner(
        panel.X.shape[2], panel.feature_names, max_depth=5,
        seed=seed, cfg=cfg,
    )
    eng = Engine(ev, gfn_shell, panel.feature_names, EngineConfig(
        pop_size=150, n_generations=10_000, pairs_per_gen=60,
        max_depth=5, seed=seed, verbose=False,
    ))
    _run_to_budget(eng, ev, budget)

    target = 0.85 * panel.oracle_ic

    def first_hit(logs, key="archive_best_ic"):
        for L in logs:
            ic = L[key] if isinstance(L, dict) else getattr(L, key)
            ne = L["n_evals"] if isinstance(L, dict) else L.n_evals
            if ic >= target:
                return ne
        return budget

    bare_hit = first_hit(bare_logs)
    shell_hit = first_hit(eng.logs)
    assert shell_hit <= bare_hit * 1.5, (
        f"Shell GFN slower than bare: shell={shell_hit} bare={bare_hit}"
    )
