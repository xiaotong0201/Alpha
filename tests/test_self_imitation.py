"""Tests for SelfImitationLearner and shared RPN utilities."""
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
from evoalpha.learners.common import (DecodeState, Vocab, valid_next_mask,
                                      SPECIAL_EOS)
from evoalpha.learners.self_imitation import SILConfig, SelfImitationLearner

FEATS = ["open", "high", "low", "close", "volume", "vwap"]


def test_vocab_rpn_roundtrip():
    vocab = Vocab(FEATS)
    rng = random.Random(0)
    for seed in range(30):
        rng.seed(seed)
        e = random_expr(rng.randint(0, 4), len(FEATS), rng, FEATS)
        tokens = e.to_rpn()
        for t in tokens:
            assert t in vocab.token_to_id, f"missing token {t}"
        e2 = from_rpn(tokens, FEATS)
        assert e2.key() == e.key()


def test_masked_decode_never_invalid():
    vocab = Vocab(FEATS)
    rng = random.Random(7)
    for _ in range(200):
        depth = rng.randint(0, 4)
        state = DecodeState(max_depth=depth)
        tokens: list[str] = []
        for _step in range(64):
            mask = valid_next_mask(state, vocab, allow_eos=state.can_finish())
            valid_ids = np.where(mask)[0]
            # Never allow PAD/HOLE during generation.
            valid_ids = [i for i in valid_ids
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


def test_complete_respects_depth_budget():
    learner = SelfImitationLearner(
        len(FEATS), FEATS, max_depth=5, seed=3,
        cfg=SILConfig(min_observations=0, train_batches=0))
    rng = random.Random(11)
    ok = 0
    for _ in range(200):
        e = random_expr(rng.randint(1, 5), len(FEATS), rng, FEATS)
        holed, path, budget = punch_hole(e, rng)
        sub = learner.complete(holed, path, budget)
        assert sub.depth <= budget + 1
        filled = holed.replace(path, sub)
        assert not any(isinstance(s, type(holed.get(path))) and
                       s.__class__.__name__ == "Hole"
                       for _, s in filled.iter_subtrees())
        ok += 1
    assert ok == 200


def _evals_to_oracle(eng, oracle_ic: float, tol: float = 0.85) -> int | None:
    """First eval count where archive |IC| >= tol * oracle."""
    target = tol * oracle_ic
    for log in eng.logs:
        if log.archive_best_ic >= target:
            return log.n_evals
    return None


def _run_to_budget(eng, ev, budget: int) -> None:
    """Run engine until ``budget`` unique evaluations (or stall)."""
    if not eng.pop.members:
        eng.initialize()
    stall = 0
    while ev.n_evals < budget and stall < 50:
        before = ev.n_evals
        eng.step()
        stall = stall + 1 if ev.n_evals == before else 0


@pytest.mark.slow
def test_sil_beats_random_on_synthetic():
    """SelfImitationLearner reaches oracle-recovering elite faster than Random."""
    seeds = [0, 1, 2]
    budget = 30_000
    sil_hits: list[int] = []
    rnd_hits: list[int] = []

    for seed in seeds:
        panel = make_panel(T=400, N=80, seed=seed)
        ev_sil = Evaluator(panel.X, panel.y)
        ev_rnd = Evaluator(panel.X, panel.y)
        cfg = EngineConfig(
            pop_size=150, n_generations=10_000, pairs_per_gen=60,
            max_depth=5, seed=seed, verbose=False,
        )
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

        eng_sil = Engine(ev_sil, sil, panel.feature_names, cfg)
        _run_to_budget(eng_sil, ev_sil, budget)

        eng_rnd = Engine(ev_rnd, rnd, panel.feature_names, cfg)
        _run_to_budget(eng_rnd, ev_rnd, budget)

        sil_hit = _evals_to_oracle(eng_sil, panel.oracle_ic)
        rnd_hit = _evals_to_oracle(eng_rnd, panel.oracle_ic)
        assert sil_hit is not None, f"SIL failed to reach oracle (seed={seed})"
        sil_hits.append(sil_hit)
        rnd_hits.append(rnd_hit or budget)

    med_sil = float(np.median(sil_hits))
    med_rnd = float(np.median(rnd_hits))
    assert med_sil < med_rnd, (
        f"SIL median evals {med_sil:.0f} >= Random {med_rnd:.0f}"
    )


def test_observe_trains_without_error():
    learner = SelfImitationLearner(
        len(FEATS), FEATS, seed=0,
        cfg=SILConfig(min_observations=5, train_batches=2, batch_size=8))
    rng = random.Random(0)
    batch = []
    for i in range(20):
        e = random_expr(2, len(FEATS), rng, FEATS)
        batch.append(Trajectory(e, e.to_rpn(), float(i), {}, "init", 0))
    learner.observe(batch)
    assert len(learner.buffer) == 20
    props = learner.propose(3)
    assert len(props) == 3
