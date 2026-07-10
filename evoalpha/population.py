"""Population + genetic operators over AlphaGen expression trees. (Agent B)

Required behaviors (all validated in AutoAlpha):
- select_pair: fitness-proportional or tournament selection.
- crossover(pa, pb): SAME-DEPTH subtree exchange only (prevents depth blowup);
  prefer swapping root genes (children of the root operator).
- random_mutation: point mutation on operator / feature / window constant,
  or subtree regrowth with small probability.
- truncate_subtree(traj, rng) -> prefix_tokens: remove one random subtree and
  return the RPN prefix for the policy to complete (policy-as-mutation).
- parent_offspring_replace(offspring): each child competes ONLY against its
  own parents (anti-takeover). For injected policy elites (no parents), compete
  against the current worst member. Sets `last_replace_rate` for diagnostics.
- Fast dedup: PCA-similarity of alpha value matrices (AutoAlpha 3.2) or, as a
  cheaper first pass, expression-hash + mutual-IC>0.95 check on admission.
"""
from __future__ import annotations
from .interfaces import Trajectory


class Population:
    def __init__(self, size: int):
        self.size = size
        self.members: list[Trajectory] = []
        self.last_replace_rate: float = 0.0

    def select_pair(self, rng):
        raise NotImplementedError  # TODO(Agent B)

    def parent_offspring_replace(self, offspring: list[Trajectory]) -> None:
        raise NotImplementedError  # TODO(Agent B)


def crossover(pa: Trajectory, pb: Trajectory, rng) -> Trajectory:
    raise NotImplementedError  # TODO(Agent B)


def random_mutation(t: Trajectory, rng) -> Trajectory:
    raise NotImplementedError  # TODO(Agent B)


def truncate_subtree(t: Trajectory, rng) -> list[int]:
    raise NotImplementedError  # TODO(Agent B)
