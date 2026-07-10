"""The pluggable Learner interface (the whole point of the harness).

A Learner sees every evaluated trajectory (GA offspring + its own proposals)
via ``observe`` and feeds the search via ``propose`` (full expressions injected
into the population) and, optionally, ``complete`` (conditional subtree
completion = policy-as-mutation).

Implementations planned (see CLAUDE.md task cards):
  - RandomLearner        : trivial baseline == pure GA           [done]
  - SelfImitationLearner : reward-weighted BC + REINFORCE        [Agent B]
  - GFlowNetLearner      : trajectory-balance, off-policy native [Agent C]
  - QFRLearner           : variance-bounded REINFORCE            [Agent C']
  - LLMMutatorLearner    : frozen LLM, in-context (no observe)   [Agent E]
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from ..expr.ast import Expr, Path, random_expr


@dataclass
class Trajectory:
    """One evaluated expression with its reward decomposition.

    ``rpn`` is precomputed so sequence learners never re-serialize.
    """
    expr: Expr
    rpn: List[str]
    reward: float
    components: Dict[str, float]
    origin: str
    generation: int


@runtime_checkable
class Learner(Protocol):
    def observe(self, batch: Sequence[Trajectory]) -> None:
        """Consume newly evaluated trajectories (called once per generation)."""
        ...

    def propose(self, n: int) -> List[Expr]:
        """Generate n complete expressions for population injection."""
        ...

    def complete(self, holed: Expr, path: Path, depth_budget: int) -> Expr:
        """Fill a Hole given surrounding context (policy-as-mutation).
        May fall back to random generation while untrained."""
        ...


class ReplayBuffer:
    """FIFO buffer with reward-quantile weighted sampling (self-imitation
    learners sample top slices; GFlowNet can sample uniformly)."""

    def __init__(self, capacity: int = 50_000):
        self.capacity = capacity
        self.data: List[Trajectory] = []

    def add(self, trajs: Sequence[Trajectory]) -> None:
        self.data.extend(trajs)
        if len(self.data) > self.capacity:
            self.data = self.data[-self.capacity:]

    def sample(self, n: int, rng: np.random.Generator,
               top_quantile: Optional[float] = None) -> List[Trajectory]:
        if not self.data:
            return []
        pool = self.data
        if top_quantile is not None:
            thr = np.quantile([t.reward for t in pool], 1 - top_quantile)
            top = [t for t in pool if t.reward >= thr]
            pool = top or pool
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        return [pool[i] for i in idx]

    def __len__(self):
        return len(self.data)


class RandomLearner:
    """Null learner: makes the harness degenerate to pure GA with random
    mutation. Every real learner is benchmarked against this."""

    def __init__(self, n_features: int, feature_names: Sequence[str],
                 max_depth: int = 4, seed: int = 0):
        self.n_features = n_features
        self.feature_names = list(feature_names)
        self.max_depth = max_depth
        self.rng = random.Random(seed)

    def observe(self, batch):
        pass

    def propose(self, n):
        return [random_expr(self.rng.randint(1, self.max_depth),
                            self.n_features, self.rng, self.feature_names)
                for _ in range(n)]

    def complete(self, holed, path, depth_budget):
        return random_expr(self.rng.randint(0, depth_budget), self.n_features,
                           self.rng, self.feature_names)
