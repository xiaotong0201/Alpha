import random

import pytest

from evoalpha.expr.ast import Hole, random_expr
from evoalpha.population.genetic import crossover, mutate

FEATS = ["open", "high", "low", "close", "volume", "vwap"]


@pytest.mark.parametrize("seed", range(30))
def test_crossover_depth_never_inflates(seed):
    rng = random.Random(seed)
    a = random_expr(rng.randint(2, 5), len(FEATS), rng, FEATS)
    b = random_expr(rng.randint(2, 5), len(FEATS), rng, FEATS)
    pair = crossover(a, b, rng)
    if pair is None:
        return
    c1, c2 = pair
    # same-depth swap => child depth bounded by its own parent's depth
    assert c1.depth <= a.depth
    assert c2.depth <= b.depth
    assert not any(isinstance(s, Hole) for _, s in c1.iter_subtrees())
    assert not any(isinstance(s, Hole) for _, s in c2.iter_subtrees())


@pytest.mark.parametrize("seed", range(30))
def test_mutate_random_completer(seed):
    rng = random.Random(seed)
    e = random_expr(rng.randint(1, 5), len(FEATS), rng, FEATS)
    m = mutate(e, len(FEATS), rng, FEATS)
    assert not any(isinstance(s, Hole) for _, s in m.iter_subtrees())


def test_mutate_uses_completer_hook():
    rng = random.Random(0)
    e = random_expr(3, len(FEATS), rng, FEATS)
    calls = {}

    def completer(holed, path, budget):
        calls["path"], calls["budget"] = path, budget
        assert any(isinstance(s, Hole) for _, s in holed.iter_subtrees())
        return random_expr(min(1, budget), len(FEATS), rng, FEATS)

    m = mutate(e, len(FEATS), rng, FEATS, completer=completer)
    assert "path" in calls
    assert not any(isinstance(s, Hole) for _, s in m.iter_subtrees())
