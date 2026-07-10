"""GFlowNet trajectory-balance learner (Agent C1).

Off-policy native: GA trajectories from ``observe`` are mixed 50/50 with
self-sampled (injected) trajectories for trajectory-balance training.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore

from ..expr.ast import Expr, Hole, from_rpn, random_expr
from ..expr.ops import DEFAULT_WINDOWS
from .base import ReplayBuffer, Trajectory
from .common import (DecodeState, SPECIAL_EOS, Vocab, rpn_to_expr_tokens,
                     valid_next_mask)
from .self_imitation import RPNPolicy, SILConfig, _require_torch


@dataclass
class GFNConfig:
    hidden_dim: int = 128
    n_layers: int = 2
    lr: float = 1e-3
    train_batches: int = 4
    batch_size: int = 32
    temperature: float = 1.0
    max_seq_len: int = 64
    max_depth: int = 5
    min_observations: int = 80
    buffer_capacity: int = 50_000
    reward_eps: float = 1e-4
    grad_clip: float = 1.0
    propose_max_retries: int = 8
    ga_mix_frac: float = 0.5
    recompute_reward: bool = False
    device: str = "cpu"


class GFlowNetLearner:
    """Trajectory-balance GFlowNet over masked RPN sequences."""

    def __init__(self, n_features: int, feature_names: Sequence[str],
                 max_depth: int = 5, seed: int = 0,
                 cfg: Optional[GFNConfig] = None):
        _require_torch()
        self.n_features = n_features
        self.feature_names = list(feature_names)
        self.max_depth = max_depth
        self.cfg = cfg or GFNConfig(max_depth=max_depth)
        self.cfg.max_depth = max_depth
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.vocab = Vocab(self.feature_names, windows=DEFAULT_WINDOWS)
        self.buffer = ReplayBuffer(self.cfg.buffer_capacity)
        policy_cfg = SILConfig(
            hidden_dim=self.cfg.hidden_dim,
            n_layers=self.cfg.n_layers,
            lr=self.cfg.lr,
            max_depth=max_depth,
            device=self.cfg.device,
        )
        self.policy = RPNPolicy(self.vocab, policy_cfg).to(self.cfg.device)
        self.log_z = nn.Parameter(torch.zeros((), device=self.cfg.device))
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + [self.log_z],
            lr=self.cfg.lr,
        )
        self._n_observed = 0
        self.last_validity_rate = 1.0
        self.last_tb_loss = 0.0
        self._torch_rng = torch.Generator(device=self.cfg.device)
        self._torch_rng.manual_seed(seed)
        self._reward_fn: Optional[Callable] = None

    def set_reward_fn(self, fn: Callable) -> None:
        """Optional hook for ``recompute_reward`` replay reweighting."""
        self._reward_fn = fn

    # ------------------------------------------------------------------ train
    def _encode_traj(self, traj: Trajectory) -> List[int]:
        toks = rpn_to_expr_tokens(traj.rpn)
        ids = []
        for t in toks:
            if t not in self.vocab.token_to_id:
                try:
                    v = float(t)
                    nearest = min(self.vocab.const_values,
                                  key=lambda c: abs(c - v))
                    t = f"{nearest:g}"
                except ValueError:
                    continue
            if t in self.vocab.token_to_id:
                ids.append(self.vocab.token_to_id[t])
        return ids + [self.vocab.eos_id]

    def _traj_reward(self, traj: Trajectory) -> float:
        if self.cfg.recompute_reward and self._reward_fn is not None:
            return float(self._reward_fn(traj))
        return float(traj.reward)

    def _forward_log_prob(self, token_ids: Sequence[int],
                          context_ids: Optional[Sequence[int]] = None
                          ) -> "torch.Tensor":
        return self.policy.log_probs_for_sequence(token_ids, context_ids)

    def _tb_loss_for_traj(self, traj: Trajectory,
                          context_ids: Optional[Sequence[int]] = None
                          ) -> "torch.Tensor":
        ids = self._encode_traj(traj)
        if len(ids) < 2:
            return torch.tensor(0.0, device=self.cfg.device)
        body = ids[:-1]
        log_pf = self._forward_log_prob(body, context_ids)
        log_r = math.log(max(self._traj_reward(traj), self.cfg.reward_eps))
        delta = self.log_z + log_pf - log_r
        return delta * delta

    def _sample_training_batch(self) -> List[Trajectory]:
        ga = [t for t in self.buffer.data if t.origin != "injected"]
        own = [t for t in self.buffer.data if t.origin == "injected"]
        n = self.cfg.batch_size
        n_ga = int(round(n * self.cfg.ga_mix_frac))
        n_own = n - n_ga
        out: List[Trajectory] = []
        if ga and n_ga:
            idx = self.np_rng.choice(len(ga), size=min(n_ga, len(ga)),
                                     replace=len(ga) < n_ga)
            out.extend(ga[i] for i in np.atleast_1d(idx))
        if own and n_own:
            idx = self.np_rng.choice(len(own), size=min(n_own, len(own)),
                                     replace=len(own) < n_own)
            out.extend(own[i] for i in np.atleast_1d(idx))
        if len(out) < n:
            pool = self.buffer.data
            if pool:
                extra = self.buffer.sample(n - len(out), self.np_rng)
                out.extend(extra)
        return out

    def _train_tb_step(self) -> float:
        trajs = self._sample_training_batch()
        if not trajs:
            return 0.0
        loss = torch.tensor(0.0, device=self.cfg.device)
        n_used = 0
        for traj in trajs:
            l = self._tb_loss_for_traj(traj)
            if l.item() == 0.0 and len(self._encode_traj(traj)) < 2:
                continue
            loss = loss + l
            n_used += 1
        if n_used == 0:
            return 0.0
        loss = loss / n_used
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.policy.parameters()) + [self.log_z],
            self.cfg.grad_clip,
        )
        self.optimizer.step()
        val = float(loss.detach())
        self.last_tb_loss = val
        return val

    def observe(self, batch: Sequence[Trajectory]) -> None:
        if not batch:
            return
        self.buffer.add(batch)
        self._n_observed += len(batch)
        if len(self.buffer) < self.cfg.min_observations // 2:
            return
        for _ in range(self.cfg.train_batches):
            self._train_tb_step()

    # ----------------------------------------------------------------- decode
    def _sample_token(self, logits: "torch.Tensor", mask: np.ndarray,
                      temperature: float) -> int:
        _require_torch()
        m = torch.tensor(mask.tolist(), dtype=torch.bool, device=logits.device)
        logits = logits.clone()
        logits[~m] = -1e9
        if temperature <= 0:
            return int(logits.argmax().item())
        probs = F.softmax(logits / temperature, dim=-1)
        return int(torch.multinomial(probs, 1, generator=self._torch_rng).item())

    def _decode_subtree(self, depth_budget: int,
                        context_ids: Optional[List[int]] = None,
                        temperature: Optional[float] = None) -> List[str]:
        temp = self.cfg.temperature if temperature is None else temperature
        state = DecodeState(max_depth=depth_budget)
        out_ids: List[int] = []
        ctx = list(context_ids or [])
        h = self.policy.init_hidden(1)
        if ctx:
            x = torch.tensor([ctx], dtype=torch.long, device=self.cfg.device)
            _, h = self.policy(x, h)
            last_id = ctx[-1]
        else:
            last_id = self.vocab.pad_id

        for _ in range(self.cfg.max_seq_len):
            x = torch.tensor([[last_id]], dtype=torch.long, device=self.cfg.device)
            logits, h = self.policy(x, h)
            mask = valid_next_mask(state, self.vocab, allow_eos=state.can_finish())
            if not mask.any():
                break
            tok_id = self._sample_token(logits[0, -1], mask, temp)
            tok = self.vocab.id_to_token[tok_id]
            if tok == SPECIAL_EOS:
                break
            if not state.apply(tok, self.vocab):
                break
            out_ids.append(tok_id)
            last_id = tok_id

        if not state.can_finish():
            return []
        return self.vocab.decode(out_ids)

    def _tokens_to_expr(self, tokens: List[str]) -> Optional[Expr]:
        if not tokens:
            return None
        try:
            e = from_rpn(tokens, self.feature_names)
        except (ValueError, KeyError):
            return None
        if e.depth > self.max_depth:
            return None
        if any(isinstance(s, Hole) for _, s in e.iter_subtrees()):
            return None
        return e

    def _context_ids_for_hole(self, holed: Expr) -> List[int]:
        toks = holed.to_rpn()
        ids = []
        for t in toks:
            if t == "<HOLE>":
                break
            if t in self.vocab.token_to_id:
                ids.append(self.vocab.token_to_id[t])
        return ids

    # ----------------------------------------------------------------- public
    def propose(self, n: int) -> List[Expr]:
        out: List[Expr] = []
        attempts = valid = 0
        for _ in range(n):
            expr = None
            for _ in range(self.cfg.propose_max_retries):
                attempts += 1
                depth = self.rng.randint(1, self.max_depth)
                if self._n_observed < self.cfg.min_observations:
                    expr = random_expr(depth, self.n_features, self.rng,
                                       self.feature_names)
                    valid += 1
                    break
                toks = self._decode_subtree(depth)
                expr = self._tokens_to_expr(toks)
                if expr is not None:
                    valid += 1
                    break
            if expr is None:
                expr = random_expr(self.rng.randint(1, self.max_depth),
                                   self.n_features, self.rng,
                                   self.feature_names)
            out.append(expr)
        self.last_validity_rate = valid / max(attempts, 1)
        return out

    def complete(self, holed: Expr, path: tuple, depth_budget: int) -> Expr:
        if self._n_observed < self.cfg.min_observations:
            return random_expr(self.rng.randint(0, depth_budget),
                               self.n_features, self.rng, self.feature_names)
        ctx = self._context_ids_for_hole(holed)
        for _ in range(self.cfg.propose_max_retries):
            toks = self._decode_subtree(depth_budget, context_ids=ctx)
            sub = self._tokens_to_expr(toks)
            if sub is not None and sub.depth <= depth_budget:
                return sub
        return random_expr(self.rng.randint(0, depth_budget), self.n_features,
                           self.rng, self.feature_names)
