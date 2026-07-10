"""Shared RPN vocabulary and validity masking for sequence learners.

Used by SelfImitationLearner (Agent B) and intended for GFlowNet / QFR /
LLM learners (Agent C).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..expr.ops import BUCKET_CONSTS, DEFAULT_WINDOWS, OP_REGISTRY

CONST_VALUES: Tuple[float, ...] = BUCKET_CONSTS

SPECIAL_EOS = "<EOS>"
SPECIAL_PAD = "<PAD>"
SPECIAL_HOLE = "<HOLE>"


@dataclass
class Vocab:
    """RPN token vocabulary built from ops, windows, and feature names."""

    feature_names: Sequence[str]
    const_values: Tuple[float, ...] = CONST_VALUES
    windows: Tuple[int, ...] = DEFAULT_WINDOWS
    token_to_id: Dict[str, int] = field(default_factory=dict)
    id_to_token: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.token_to_id:
            return
        toks: List[str] = []
        for name in self.feature_names:
            toks.append(f"${name}")
        for v in self.const_values:
            toks.append(f"{v:g}")
        for op_name, op in OP_REGISTRY.items():
            if op.windowed:
                for w in self.windows:
                    toks.append(f"{op_name}@{w}")
            else:
                toks.append(op_name)
        toks.extend([SPECIAL_EOS, SPECIAL_PAD, SPECIAL_HOLE])
        self.id_to_token = toks
        self.token_to_id = {t: i for i, t in enumerate(toks)}

    @property
    def size(self) -> int:
        return len(self.id_to_token)

    @property
    def eos_id(self) -> int:
        return self.token_to_id[SPECIAL_EOS]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[SPECIAL_PAD]

    @property
    def hole_id(self) -> int:
        return self.token_to_id[SPECIAL_HOLE]

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id[t] for t in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token[i] for i in ids]

    def is_leaf(self, tok: str) -> bool:
        if tok.startswith("$"):
            return True
        if tok in (SPECIAL_EOS, SPECIAL_PAD, SPECIAL_HOLE):
            return False
        if tok in OP_REGISTRY:
            return False
        base, _, _ = tok.partition("@")
        return base not in OP_REGISTRY

    def op_arity(self, tok: str) -> Optional[int]:
        base, _, wstr = tok.partition("@")
        if base not in OP_REGISTRY:
            return None
        op = OP_REGISTRY[base]
        if op.windowed and not wstr:
            return None
        return op.arity

    def leaf_tokens(self) -> List[str]:
        leaves = [f"${n}" for n in self.feature_names]
        leaves += [f"{v:g}" for v in self.const_values]
        return leaves

    def op_tokens(self) -> List[str]:
        out: List[str] = []
        for name, op in OP_REGISTRY.items():
            if op.windowed:
                for w in self.windows:
                    out.append(f"{name}@{w}")
            else:
                out.append(name)
        return out


@dataclass
class DecodeState:
    """Postfix partial-parse state for validity masking (AlphaGen section3.1 style)."""

    stack_depths: List[int] = field(default_factory=list)
    max_depth: int = 5

    @property
    def stack_size(self) -> int:
        return len(self.stack_depths)

    def clone(self) -> "DecodeState":
        return DecodeState(list(self.stack_depths), self.max_depth)

    def apply(self, tok: str, vocab: Vocab) -> bool:
        """Apply token; return False if invalid."""
        ar = vocab.op_arity(tok)
        if ar is None:
            if not vocab.is_leaf(tok):
                return False
            if self.stack_size > 0 and self.max_depth < 0:
                return False
            self.stack_depths.append(0)
            return True
        if self.stack_size < ar:
            return False
        args = self.stack_depths[-ar:]
        del self.stack_depths[-ar:]
        depth = 1 + (max(args) if args else 0)
        if depth > self.max_depth:
            return False
        self.stack_depths.append(depth)
        return True

    def can_finish(self) -> bool:
        return self.stack_size == 1

    def min_ops_remaining(self) -> int:
        return max(0, self.stack_size - 1)


def valid_next_mask(state: DecodeState, vocab: Vocab,
                    allow_eos: bool = True) -> np.ndarray:
    """Boolean mask over vocab.size - True iff token keeps prefix completable."""
    mask = np.zeros(vocab.size, dtype=bool)
    for i, tok in enumerate(vocab.id_to_token):
        if tok in (SPECIAL_PAD, SPECIAL_HOLE):
            continue
        if tok == SPECIAL_EOS:
            if allow_eos and state.can_finish():
                mask[i] = True
            continue
        st = state.clone()
        if st.apply(tok, vocab) and _still_completable(st):
            mask[i] = True
    return mask


def _still_completable(state: DecodeState) -> bool:
    """Cheap postfix completability check (AlphaGen one-step feasibility)."""
    if state.can_finish():
        return True
    if state.stack_size == 0:
        return state.max_depth >= 0
    return state.min_ops_remaining() <= _max_ops_feasible(state)


def _max_ops_feasible(state: DecodeState) -> int:
    """Upper bound on remaining operators given depth budget."""
    if not state.stack_depths:
        return state.max_depth * 2
    top = max(state.stack_depths)
    slack = max(0, state.max_depth - top)
    return state.stack_size + slack * 2


def rpn_to_expr_tokens(rpn: Sequence[str]) -> List[str]:
    """Strip EOS if present."""
    out = [t for t in rpn if t != SPECIAL_EOS]
    return out
