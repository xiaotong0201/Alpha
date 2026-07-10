import random

import pytest

from evoalpha.expr.ast import (Hole, from_rpn, punch_hole, random_expr,
                               subtrees_at_depth)

FEATS = ["open", "high", "low", "close", "volume", "vwap"]


@pytest.mark.parametrize("seed", range(20))
def test_rpn_roundtrip(seed):
    rng = random.Random(seed)
    e = random_expr(rng.randint(0, 5), len(FEATS), rng, FEATS)
    tokens = e.to_rpn()
    e2 = from_rpn(tokens, FEATS)
    assert e2.key() == e.key()
    assert e2.to_rpn() == tokens


@pytest.mark.parametrize("seed", range(20))
def test_random_expr_depth_bound(seed):
    rng = random.Random(seed)
    d = rng.randint(0, 5)
    e = random_expr(d, len(FEATS), rng, FEATS)
    assert e.depth <= d


@pytest.mark.parametrize("seed", range(20))
def test_punch_hole_and_refill(seed):
    rng = random.Random(seed)
    e = random_expr(rng.randint(1, 5), len(FEATS), rng, FEATS)
    holed, path, budget = punch_hole(e, rng)
    assert budget >= 0
    holes = [s for _, s in holed.iter_subtrees() if isinstance(s, Hole)]
    assert len(holes) == 1
    fill = random_expr(rng.randint(0, budget), len(FEATS), rng, FEATS)
    out = holed.replace(path, fill)
    assert not any(isinstance(s, Hole) for _, s in out.iter_subtrees())
    # punch_hole floors the budget at 1 (leaves may grow into shallow
    # subtrees), so depth can inflate by at most 1; the engine's max_depth
    # gate is the hard cap.
    assert out.depth <= e.depth + 1


def test_subtrees_at_depth_consistency():
    rng = random.Random(7)
    e = random_expr(4, len(FEATS), rng, FEATS)
    for d in range(e.depth + 1):
        for path, sub in subtrees_at_depth(e, d):
            assert sub.depth == d
            # path really addresses that subtree
            probe = e
            for i in path:
                probe = probe.args[i]
            assert probe.key() == sub.key()
