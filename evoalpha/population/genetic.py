"""Genetic operators.

Crossover follows AutoAlpha's same-depth constraint: the swapped subtrees
must have equal depth so offspring depth never inflates. Mutation supports a
pluggable *completer* -- if a Learner implements ``complete(tree_with_hole,
path, depth_budget)``, mutation becomes **policy-as-mutation**; otherwise it
falls back to random subtree regeneration.
"""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Sequence, Tuple

from ..expr.ast import Expr, Hole, punch_hole, random_expr, subtrees_at_depth

Completer = Callable[[Expr, tuple, int], Expr]
# signature: (tree_with_hole, hole_path, depth_budget) -> subtree filling it


def crossover(a: Expr, b: Expr, rng: random.Random,
              max_tries: int = 8) -> Optional[Tuple[Expr, Expr]]:
    """Same-depth subtree swap. Returns two children, or None if the parents
    share no common non-root subtree depth."""
    depths_a = {s.depth for p, s in a.iter_subtrees() if p}
    depths_b = {s.depth for p, s in b.iter_subtrees() if p}
    common = sorted(depths_a & depths_b)
    if not common:
        return None
    for _ in range(max_tries):
        d = rng.choice(common)
        pa, sa = rng.choice(subtrees_at_depth(a, d))
        pb, sb = rng.choice(subtrees_at_depth(b, d))
        if pa == () or pb == ():
            continue
        child1 = a.replace(pa, sb)
        child2 = b.replace(pb, sa)
        return child1, child2
    return None


def mutate(expr: Expr, n_features: int, rng: random.Random,
           feature_names: Sequence[str],
           completer: Optional[Completer] = None) -> Expr:
    """Subtree mutation. With ``completer`` (policy-as-mutation) the truncated
    hole is filled by the learner conditioned on the surrounding tree;
    without it, a random subtree of the same depth budget is grown."""
    holed, path, budget = punch_hole(expr, rng)
    if completer is not None:
        sub = completer(holed, path, budget)
    else:
        sub = random_expr(rng.randint(0, budget), n_features, rng,
                          feature_names)
    out = holed.replace(path, sub)
    assert not any(isinstance(s, Hole) for _, s in out.iter_subtrees())
    return out
