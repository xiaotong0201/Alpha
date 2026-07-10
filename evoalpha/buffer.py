"""Shared replay buffer. Contract:
- add(trajs): dedup by expression hash (keep max-reward copy).
- sample_prioritized(n): mixture of (a) uniform over all, (b) uniform over
  top-decile by reward. Ratio 50/50 to start; expose as config later.
- best_reward property for logging.
Implementation: plain lists + a dict index are fine at 2e5 scale. (Agent B)
"""
from __future__ import annotations
from .interfaces import Trajectory


class ReplayBuffer:
    def __init__(self, capacity: int = 200_000):
        self.capacity = capacity
        self._items: list[Trajectory] = []
        self._index: dict[int, int] = {}   # expr hash -> position
        self.best_reward: float = float("-inf")

    def add(self, trajs: list[Trajectory]) -> None:
        raise NotImplementedError  # TODO(Agent B): dedup, eviction (FIFO on low-reward half)

    def sample_prioritized(self, n: int) -> list[Trajectory]:
        raise NotImplementedError  # TODO(Agent B)

    def __len__(self):
        return len(self._items)
