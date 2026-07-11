"""Defensive parsing of LLM-returned alpha formula strings.

Accepts RPN (whitespace-separated tokens) or function-call infix as produced
by ``Expr.to_str()``.  Every token is whitelisted against ``OP_REGISTRY``,
``feature_names``, and bucketed constants before building an ``Expr``.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from ..expr.ast import Expr, Feature, Const, OpNode, from_rpn
from ..expr.ops import BUCKET_CONSTS, DEFAULT_WINDOWS, OP_REGISTRY, Op

_CODE_BLOCK_RE = re.compile(
    r"```(?:\w*\n)?(.*?)```", re.DOTALL | re.IGNORECASE
)
_FORMULA_LINE_RE = re.compile(
    r"(?:formula|expression|alpha)\s*[:=]\s*(.+)",
    re.IGNORECASE,
)


class ParseError(Exception):
    """Rejected formula string (whitelist or syntax)."""


def _snap_const(value: float) -> float:
    """Snap to nearest bucket constant (sequence-learner vocab alignment)."""
    return min(BUCKET_CONSTS, key=lambda c: abs(c - value))


def extract_formula_text(raw: str) -> str:
    """Pull a single formula line from free-form LLM output."""
    text = raw.strip()
    if not text:
        raise ParseError("empty response")
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        text = blocks[0].strip()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _FORMULA_LINE_RE.match(line)
        if m:
            return m.group(1).strip().rstrip(".")
        if line.lower().startswith(("here", "the formula", "output")):
            continue
        return line.rstrip(".")
    raise ParseError("no formula line found")


def _whitelist_const(value: float) -> float:
    snapped = _snap_const(value)
    if abs(snapped - value) > 1e-6:
        raise ParseError(f"constant {value:g} not in whitelist")
    return snapped


def _validate_expr(expr: Expr, feature_names: Sequence[str],
                   max_depth: int) -> Expr:
    allowed_feats = set(feature_names)
    for _, node in expr.iter_subtrees():
        if isinstance(node, Feature):
            if node.name not in allowed_feats:
                raise ParseError(f"unknown feature ${node.name}")
        elif isinstance(node, Const):
            _whitelist_const(node.value)
        elif isinstance(node, OpNode):
            if node.op.name not in OP_REGISTRY:
                raise ParseError(f"unknown operator {node.op.name}")
            if node.op.windowed:
                if node.window not in DEFAULT_WINDOWS:
                    raise ParseError(
                        f"window {node.window} not in {DEFAULT_WINDOWS}"
                    )
    if expr.depth > max_depth:
        raise ParseError(f"depth {expr.depth} exceeds max {max_depth}")
    return expr


def _tokenize_infix(text: str) -> List[str]:
    """Tokenize function-call infix (``op($a, 5)`` style)."""
    tokens: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c in "(),":
            tokens.append(c)
            i += 1
            continue
        if c == "$":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            if j == i + 1:
                raise ParseError(f"bad feature token at {i}")
            tokens.append(text[i:j])
            i = j
            continue
        if c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i + 1
            while j < n and (text[j].isdigit() or text[j] in ".eE+-"
                             and j > i):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if c == "@" and tokens and tokens[-1] not in "(),":
            # ``ts_mean@10`` window suffix glued to op name
            j = i + 1
            while j < n and text[j].isdigit():
                j += 1
            tokens[-1] = tokens[-1] + text[i:j]
            i = j
            continue
        raise ParseError(f"unexpected character {c!r} at {i}")
    return tokens


class _InfixParser:
    """Parse ``op(arg, ...)`` trees (no infix ``+`` / ``*`` operators)."""

    def __init__(self, tokens: Sequence[str], feature_names: Sequence[str]):
        self.tokens = list(tokens)
        self.pos = 0
        self.feature_names = feature_names
        self.name_to_idx = {n: i for i, n in enumerate(feature_names)}

    def _peek(self) -> Optional[str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: Optional[str] = None) -> str:
        tok = self._peek()
        if tok is None:
            raise ParseError("unexpected end of input")
        if expected is not None and tok != expected:
            raise ParseError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        expr = self._parse_expr()
        if self.pos != len(self.tokens):
            raise ParseError(f"trailing tokens: {self.tokens[self.pos:]}")
        return expr

    def _parse_expr(self) -> Expr:
        tok = self._peek()
        if tok is None:
            raise ParseError("empty expression")
        if tok.startswith("$"):
            self._consume()
            name = tok[1:]
            if name not in self.name_to_idx:
                raise ParseError(f"unknown feature ${name}")
            return Feature(self.name_to_idx[name], name)
        if self._is_number(tok):
            self._consume()
            return Const(_whitelist_const(float(tok)))
        if self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1] == "(":
            return self._parse_call()
        raise ParseError(f"unknown token {tok!r}")

    @staticmethod
    def _is_int(tok: Optional[str]) -> bool:
        if tok is None:
            return False
        try:
            v = float(tok)
            return v.is_integer()
        except ValueError:
            return False

    @staticmethod
    def _check_window(window: int) -> int:
        if window not in DEFAULT_WINDOWS:
            raise ParseError(f"window {window} not in {DEFAULT_WINDOWS}")
        return window

    @staticmethod
    def _is_number(tok: str) -> bool:
        try:
            float(tok)
            return True
        except ValueError:
            return False

    @staticmethod
    def _base_op(tok: str) -> str:
        return tok.partition("@")[0]

    def _parse_call(self) -> Expr:
        name_tok = self._consume()
        base, _, win_suffix = name_tok.partition("@")
        if base not in OP_REGISTRY:
            raise ParseError(f"unknown operator {base}")
        op: Op = OP_REGISTRY[base]
        self._consume("(")
        args: List[Expr] = []
        window: Optional[int] = None
        if win_suffix:
            if not op.windowed:
                raise ParseError(f"{base} does not take @window suffix")
            window = self._check_window(int(win_suffix))
        if self._peek() != ")":
            while True:
                if (op.windowed and window is None and len(args) == op.arity
                        and self._is_int(self._peek())):
                    window = self._check_window(int(self._consume()))
                    break
                args.append(self._parse_expr())
                nxt = self._peek()
                if nxt == ")":
                    break
                if nxt != ",":
                    raise ParseError(f"expected ',' or ')', got {nxt!r}")
                self._consume(",")
                if self._peek() == ")":
                    break
        self._consume(")")
        if op.windowed and window is None:
            raise ParseError(f"{base} requires integer window argument")
        if len(args) != op.arity:
            raise ParseError(
                f"{base} expects {op.arity} expr args, got {len(args)}"
            )
        return OpNode(op, tuple(args), window)


def _looks_like_rpn(text: str) -> bool:
    """Heuristic: no parentheses and every token is RPN-shaped."""
    if "(" in text or ")" in text:
        return False
    toks = text.split()
    if len(toks) < 1:
        return False
    for t in toks:
        if t.startswith("$"):
            continue
        base = t.partition("@")[0]
        if base in OP_REGISTRY:
            continue
        try:
            float(t)
        except ValueError:
            return False
    return True


def parse_formula(raw: str, feature_names: Sequence[str],
                  max_depth: int = 5) -> Expr:
    """Parse LLM output into a whitelisted ``Expr``.

    Raises ``ParseError`` on any rejection.
    """
    text = extract_formula_text(raw)
    if _looks_like_rpn(text):
        tokens = text.split()
        for t in tokens:
            base = t.partition("@")[0]
            if not (t.startswith("$") or base in OP_REGISTRY):
                try:
                    _whitelist_const(float(t))
                except ValueError:
                    raise ParseError(f"unknown RPN token {t!r}") from None
        expr = from_rpn(tokens, feature_names)
    else:
        toks = _tokenize_infix(text)
        expr = _InfixParser(toks, feature_names).parse()
    return _validate_expr(expr, feature_names, max_depth)


def try_parse_formula(raw: str, feature_names: Sequence[str],
                      max_depth: int = 5) -> Optional[Expr]:
    """Return ``Expr`` or ``None`` (never raises)."""
    try:
        return parse_formula(raw, feature_names, max_depth)
    except (ParseError, ValueError, KeyError, AssertionError):
        return None
