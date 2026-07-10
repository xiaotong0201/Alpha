"""Core interfaces for EvoAlpha.

Design principle: the ERL shell (population + buffer + injection) must not
know which learner is inside. Any generator that satisfies `AlphaGenerator`
can be wrapped. This is the contract that makes the 2x3 experiment matrix
({REINFORCE, QFR, GFlowNet} x {with/without shell}) possible with one codebase.

Expression representation: we reuse AlphaGen's RPN token / expression classes
(alphagen.data.expression) rather than reinventing them. An `Expr` below is
an opaque handle; the shell only needs equality, hashing, subtree access and
evaluation through the Evaluator.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Sequence


# --------------------------------------------------------------------------
# Data records
# --------------------------------------------------------------------------

@dataclass
class Trajectory:
    """One complete construction of an expression, learner-agnostic.

    tokens: the RPN token id sequence that builds the expression.
    expr:   the parsed expression object (AlphaGen Expr).
    reward: composite scalar reward (see rewards.py).
    parts:  reward decomposition, e.g. {"ic": ..., "novelty": ..., "stability": ...}.
    origin: "policy" | "crossover" | "mutation" | "init" — used for analysis
            (e.g. what fraction of buffer top-decile comes from GA vs policy).
    """
    tokens: Sequence[int]
    expr: "Expr"  # noqa: F821  (AlphaGen expression type)
    reward: float
    parts: dict = field(default_factory=dict)
    origin: str = "policy"


# --------------------------------------------------------------------------
# The plug-in contract
# --------------------------------------------------------------------------

class AlphaGenerator(ABC):
    """Every learner (REINFORCE / QFR / GFlowNet) implements exactly this.

    The shell interacts with the learner ONLY through these five methods.
    Anything learner-specific (baselines, flow matching, entropy schedules)
    stays inside the implementation.
    """

    @abstractmethod
    def sample(self, n: int, temperature: float = 1.0) -> list[Trajectory]:
        """Generate n complete expressions from scratch (rewards left at 0;
        the shell fills them in after evaluation)."""

    @abstractmethod
    def complete(self, prefix_tokens: Sequence[int], temperature: float = 1.0) -> Trajectory:
        """Policy-as-mutation entry point: given a partial RPN prefix
        (a parent expression with one subtree removed), sample a completion.
        Learners that cannot condition on a prefix may raise NotImplementedError;
        the shell then falls back to random mutation for that learner.
        """

    @abstractmethod
    def train_step(self, batch: list[Trajectory]) -> dict:
        """One gradient update from a batch of (trajectory, reward) pairs.

        Implementations decide how to use off-policy data:
          - REINFORCE/QFR: weighted behavior cloning on high-reward samples
            (self-imitation) + on-policy PG on own samples (flagged by origin).
          - GFlowNet: trajectory-balance loss treats any trajectory as valid
            off-policy data — this is a genuine advantage worth reporting.
        Returns a metrics dict for logging.
        """

    @abstractmethod
    def save(self, path: str) -> None: ...

    @abstractmethod
    def load(self, path: str) -> None: ...


class Evaluator(ABC):
    """Computes reward components for a batch of expressions.

    Single choke point for data access -> makes train/valid/test discipline
    auditable in one file. MUST only ever expose train-period IC to rewards.
    """

    @abstractmethod
    def evaluate(self, exprs: list["Expr"]) -> list[dict]:  # noqa: F821
        """Return per-expression dicts: {"ic": float, "icir": float, "valid": bool}."""

    @abstractmethod
    def mutual_ic(self, expr: "Expr", others: list["Expr"]) -> list[float]:  # noqa: F821
        """|corr| of alpha values vs each expression in `others` (for novelty
        and archive admission). Implementations should cache alpha value
        matrices — this is the hot path."""
