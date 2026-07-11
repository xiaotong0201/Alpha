"""Tests for QFRLearner (variance-bounded REINFORCE)."""
from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

torch = pytest.importorskip("torch")

from evoalpha.data.synthetic import make_panel
from evoalpha.engine import Engine, EngineConfig
from evoalpha.eval.reward import Evaluator
from evoalpha.expr.ast import from_rpn, punch_hole, random_expr
from evoalpha.learners.base import RandomLearner, Trajectory
from evoalpha.learners.common import DecodeState, Vocab, valid_next_mask, SPECIAL_EOS
from evoalpha.learners.qfr import QFRConfig, QFRLearner

FEATS = ["open", "high", "low", "close", "volume", "vwap"]


def test_greedy_decode_is_deterministic():
    learner = QFRLearner(
        len(FEATS), FEATS, seed=0,
        cfg=QFRConfig(min_observations=0, train_batches=0))
    a = learner._decode_greedy_subtree(3)
    b = learner._decode_greedy_subtree(3)
    assert a == b


def test_bc_uses_ga_only():
    """REINFORCE batch must not alter BC pool filtering."""
    learner = QFRLearner(
        len(FEATS), FEATS, seed=0,
        cfg=QFRConfig(min_observations=5, train_batches=1, batch_size=8))
    rng = random.Random(0)
    batch = []
    for i in range(10):
        e = random_expr(2, len(FEATS), rng, FEATS)
        batch.append(Trajectory(e, e.to_rpn(), float(i), {}, "crossover", 0))
    for i in range(5):
        e = random_expr(2, len(FEATS), rng, FEATS)
        batch.append(Trajectory(e, e.to_rpn(), float(i + 10), {}, "injected", 1))
    learner.observe(batch)
    assert len(learner._ga_pool()) == 10
    assert all(t.origin != "injected" for t in learner._ga_pool())


def test_reinforce_runs_on_injected_only():
    learner = QFRLearner(
        len(FEATS), FEATS, seed=0,
        cfg=QFRConfig(min_observations=5, train_batches=0))
    rng = random.Random(1)
    ga = []
    for i in range(15):
        e = random_expr(2, len(FEATS), rng, FEATS)
        ga.append(Trajectory(e, e.to_rpn(), 0.01 * i, {}, "mutation", 0))
    learner.observe(ga)
    injected = []
    for i in range(4):
        e = random_expr(2, len(FEATS), rng, FEATS)
        injected.append(Trajectory(e, e.to_rpn(), 0.05 + i * 0.01, {}, "injected", 1))
    loss = learner._train_reinforce_step(injected)
    assert isinstance(loss, float)


def test_complete_respects_depth_budget():
    learner = QFRLearner(
        len(FEATS), FEATS, max_depth=5, seed=3,
        cfg=QFRConfig(min_observations=0, train_batches=0))
    rng = random.Random(11)
    for _ in range(100):
        e = random_expr(rng.randint(1, 5), len(FEATS), rng, FEATS)
        holed, path, budget = punch_hole(e, rng)
        sub = learner.complete(holed, path, budget)
        assert sub.depth <= budget + 1


def test_masked_decode_never_invalid():
    vocab = Vocab(FEATS)
    rng = random.Random(7)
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


def _evals_to_oracle(eng, oracle_ic: float, tol: float = 0.85) -> int | None:
    target = tol * oracle_ic
    for log in eng.logs:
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


@pytest.mark.slow
def test_qfr_beats_random_on_synthetic():
    """QFRLearner reaches oracle-recovering elite faster than Random."""
    seeds = [0, 1, 2]
    budget = 30_000
    qfr_hits: list[int] = []
    rnd_hits: list[int] = []

    for seed in seeds:
        panel = make_panel(T=400, N=80, seed=seed)
        ev_qfr = Evaluator(panel.X, panel.y)
        ev_rnd = Evaluator(panel.X, panel.y)
        cfg = EngineConfig(
            pop_size=150, n_generations=10_000, pairs_per_gen=60,
            max_depth=5, seed=seed, verbose=False,
        )
        qfr_cfg = QFRConfig(
            min_observations=40, train_batches=2, batch_size=32,
            top_quantile=0.15, max_depth=5,
        )
        qfr = QFRLearner(
            panel.X.shape[2], panel.feature_names, max_depth=5,
            seed=seed, cfg=qfr_cfg,
        )
        rnd = RandomLearner(panel.X.shape[2], panel.feature_names,
                            max_depth=5, seed=seed)

        eng_qfr = Engine(ev_qfr, qfr, panel.feature_names, cfg)
        _run_to_budget(eng_qfr, ev_qfr, budget)

        eng_rnd = Engine(ev_rnd, rnd, panel.feature_names, cfg)
        _run_to_budget(eng_rnd, ev_rnd, budget)

        qfr_hit = _evals_to_oracle(eng_qfr, panel.oracle_ic)
        rnd_hit = _evals_to_oracle(eng_rnd, panel.oracle_ic)
        assert qfr_hit is not None, f"QFR failed to reach oracle (seed={seed})"
        qfr_hits.append(qfr_hit)
        rnd_hits.append(rnd_hit or budget)

    med_qfr = float(np.median(qfr_hits))
    med_rnd = float(np.median(rnd_hits))
    assert med_qfr < med_rnd, (
        f"QFR median evals {med_qfr:.0f} >= Random {med_rnd:.0f}"
    )


def test_observe_trains_without_error():
    learner = QFRLearner(
        len(FEATS), FEATS, seed=0,
        cfg=QFRConfig(min_observations=5, train_batches=2, batch_size=8))
    rng = random.Random(0)
    batch = []
    for i in range(20):
        e = random_expr(2, len(FEATS), rng, FEATS)
        batch.append(Trajectory(e, e.to_rpn(), float(i), {}, "init", 0))
    learner.observe(batch)
    assert len(learner.buffer) == 20
    props = learner.propose(3)
    assert len(props) == 3
