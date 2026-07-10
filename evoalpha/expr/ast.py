"""Expression trees (ASTs) for formulaic alphas.

An alpha is a tree whose leaves are raw features (or constants) and whose
internal nodes are operators from ``ops.OP_REGISTRY``. The same object supports
- direct vectorized evaluation on a (T, N, F) panel,
- RPN (reverse Polish) serialization for sequence-model learners,
- subtree surgery (extract / replace / holes) for genetic operators and
  policy-as-mutation.

Depth convention (follows AutoAlpha): a leaf has depth 0; ``depth`` of a node
is 1 + max(children depths). "Root genes" are the immediate children of the
root operator.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .ops import (ALL_OPS, BINARY_OPS, BUCKET_CONSTS, DEFAULT_WINDOWS,
                  OP_REGISTRY, ROLL1_OPS, ROLL2_OPS, UNARY_OPS, Op)

Path = Tuple[int, ...]  # sequence of child indices from the root


# ---------------------------------------------------------------------------
# nodes
# ---------------------------------------------------------------------------

class Expr:
    """Base class. Subclasses: Feature, Const, OpNode, Hole."""

    # -- structure -----------------------------------------------------------
    @property
    def children(self) -> Sequence["Expr"]:
        return ()

    @property
    def depth(self) -> int:
        ch = self.children
        return 0 if not ch else 1 + max(c.depth for c in ch)

    @property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)

    def iter_subtrees(self, _path: Path = ()) -> Iterator[Tuple[Path, "Expr"]]:
        yield _path, self
        for i, c in enumerate(self.children):
            yield from c.iter_subtrees(_path + (i,))

    def get(self, path: Path) -> "Expr":
        node: Expr = self
        for i in path:
            node = node.children[i]
        return node

    def replace(self, path: Path, sub: "Expr") -> "Expr":
        """Return a *new* tree with the subtree at ``path`` replaced."""
        if not path:
            return sub
        head, rest = path[0], path[1:]
        ch = list(self.children)
        ch[head] = ch[head].replace(rest, sub)
        return self._with_children(ch)

    def _with_children(self, ch: List["Expr"]) -> "Expr":  # pragma: no cover
        raise NotImplementedError

    def clone(self) -> "Expr":
        return self.replace((), self)  # nodes are immutable; sharing is fine

    # -- evaluation / serialization ------------------------------------------
    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """X: (T, N, F) -> (T, N)."""
        raise NotImplementedError

    def to_rpn(self) -> List[str]:
        raise NotImplementedError

    def key(self) -> str:
        """Canonical string, used for caching / dedup of identical trees."""
        return " ".join(self.to_rpn())

    def __repr__(self) -> str:  # pragma: no cover
        return self.to_str()

    def to_str(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Feature(Expr):
    idx: int
    name: str = ""

    def evaluate(self, X):
        return X[:, :, self.idx].astype(float)

    def to_rpn(self):
        return [f"${self.name or self.idx}"]

    def to_str(self):
        return f"${self.name or self.idx}"

    def _with_children(self, ch):
        return self


@dataclass(frozen=True)
class Const(Expr):
    value: float

    def evaluate(self, X):
        T, N, _ = X.shape
        return np.full((T, N), float(self.value))

    def to_rpn(self):
        return [f"{self.value:g}"]

    def to_str(self):
        return f"{self.value:g}"

    def _with_children(self, ch):
        return self


@dataclass(frozen=True)
class Hole(Expr):
    """Placeholder left by truncation; a Learner.complete() must fill it.

    ``depth_budget`` tells the completer how deep the replacement may be.
    Trees containing a Hole cannot be evaluated.
    """
    depth_budget: int = 1

    def evaluate(self, X):
        raise ValueError("cannot evaluate an expression containing a Hole")

    def to_rpn(self):
        return ["<HOLE>"]

    def to_str(self):
        return "?"

    def _with_children(self, ch):
        return self


@dataclass(frozen=True)
class OpNode(Expr):
    op: Op
    args: Tuple[Expr, ...]
    window: Optional[int] = None

    def __post_init__(self):
        assert len(self.args) == self.op.arity, self.op.name
        assert (self.window is not None) == self.op.windowed, self.op.name

    @property
    def children(self):
        return self.args

    def _with_children(self, ch):
        return OpNode(self.op, tuple(ch), self.window)

    def evaluate(self, X):
        vals = [a.evaluate(X) for a in self.args]
        if self.op.windowed:
            return self.op.fn(*vals, self.window)
        return self.op.fn(*vals)

    def to_rpn(self):
        toks: List[str] = []
        for a in self.args:
            toks += a.to_rpn()
        toks.append(f"{self.op.name}@{self.window}" if self.op.windowed
                    else self.op.name)
        return toks

    def to_str(self):
        inner = ", ".join(a.to_str() for a in self.args)
        if self.op.windowed:
            return f"{self.op.name}({inner}, {self.window})"
        return f"{self.op.name}({inner})"


# ---------------------------------------------------------------------------
# RPN parsing (round-trips with to_rpn)
# ---------------------------------------------------------------------------

def from_rpn(tokens: Sequence[str], feature_names: Sequence[str]) -> Expr:
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    stack: List[Expr] = []
    for tok in tokens:
        if tok.startswith("$"):
            name = tok[1:]
            stack.append(Feature(name_to_idx[name], name))
        elif tok == "<HOLE>":
            stack.append(Hole())
        else:
            base, _, wstr = tok.partition("@")
            if base in OP_REGISTRY:
                op = OP_REGISTRY[base]
                args = tuple(stack[-op.arity:])
                del stack[-op.arity:]
                stack.append(OpNode(op, args, int(wstr) if wstr else None))
            else:
                stack.append(Const(float(tok)))
    if len(stack) != 1:
        raise ValueError(f"invalid RPN: {tokens}")
    return stack[0]


# ---------------------------------------------------------------------------
# random generation
# ---------------------------------------------------------------------------

def random_expr(depth: int,
                n_features: int,
                rng: random.Random,
                feature_names: Optional[Sequence[str]] = None,
                windows: Sequence[int] = DEFAULT_WINDOWS,
                p_const: float = 0.05) -> Expr:
    """Uniform-ish random tree of exactly the requested depth (leaves at 0)."""
    if depth == 0:
        if rng.random() < p_const:
            return Const(rng.choice(BUCKET_CONSTS))
        i = rng.randrange(n_features)
        return Feature(i, feature_names[i] if feature_names else str(i))

    op = rng.choice(ALL_OPS)
    w = rng.choice(list(windows)) if op.windowed else None
    # at least one child must carry the full remaining depth
    deep_slot = rng.randrange(op.arity)
    args = []
    for k in range(op.arity):
        d = depth - 1 if k == deep_slot else rng.randint(0, depth - 1)
        args.append(random_expr(d, n_features, rng, feature_names, windows,
                                p_const))
    return OpNode(op, tuple(args), w)


# ---------------------------------------------------------------------------
# subtree utilities shared by genetic operators
# ---------------------------------------------------------------------------

def subtrees_at_depth(expr: Expr, depth: int) -> List[Tuple[Path, Expr]]:
    return [(p, s) for p, s in expr.iter_subtrees() if s.depth == depth]


def random_internal_path(expr: Expr, rng: random.Random,
                         include_root: bool = False) -> Optional[Path]:
    cands = [p for p, s in expr.iter_subtrees()
             if (include_root or p) ]
    return rng.choice(cands) if cands else None


def punch_hole(expr: Expr, rng: random.Random) -> Tuple[Expr, Path, int]:
    """Truncate a random non-root subtree, leaving a Hole with its depth
    budget. Returns (tree_with_hole, path, depth_budget). This is the
    interface consumed by Learner.complete() (policy-as-mutation)."""
    path = random_internal_path(expr, rng, include_root=False)
    if path is None:  # single-leaf tree: replace the root itself
        path = ()
    budget = max(expr.get(path).depth, 1)
    return expr.replace(path, Hole(budget)), path, budget
