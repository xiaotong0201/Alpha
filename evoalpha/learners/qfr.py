"""QuantFactor REINFORCE learner (Agent C2).

Variance-bounded REINFORCE per Zhao et al. (arXiv:2409.05144): the policy
gradient uses an action-greedy baseline ``r(sample) - r(greedy)`` instead of
a critic network or batch-mean baseline.

Theory note (see ``docs/agents/C_generators.md``): QFR is on-policy on
self-samples. GA trajectories enter training **only** via weighted behavior
cloning pretraining - never in the REINFORCE gradient.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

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
class QFRConfig:
    hidden_dim: int = 128
    n_layers: int = 2
    lr: float = 1e-3
    train_batches: int = 4
    batch_size: int = 32
    top_quantile: float = 0.2
    temperature: float = 1.0
    max_seq_len: int = 64
    max_depth: int = 5
    min_observations: int = 80
    buffer_capacity: int = 50_000
    reinforce_weight: float = 1.0
    entropy_coef: float = 0.01
    grad_clip: float = 1.0
    propose_max_retries: int = 8
    greedy_baseline_ema: float = 0.95
    device: str = "cpu"


def _net_cfg(cfg: QFRConfig) -> SILConfig:
    return SILConfig(
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        lr=cfg.lr,
        max_seq_len=cfg.max_seq_len,
        max_depth=cfg.max_depth,
        device=cfg.device,
    )


class QFRLearner:
    """Weighted BC on GA trajectories + variance-bounded REINFORCE on injected."""

    def __init__(self, n_features: int, feature_names: Sequence[str],
                 max_depth: int = 5, seed: int = 0,
                 cfg: Optional[QFRConfig] = None):
        _require_torch()
        self.n_features = n_features
        self.feature_names = list(feature_names)
        self.max_depth = max_depth
        self.cfg = cfg or QFRConfig(max_depth=max_depth)
        self.cfg.max_depth = max_depth
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.vocab = Vocab(self.feature_names, windows=DEFAULT_WINDOWS)
        self.buffer = ReplayBuffer(self.cfg.buffer_capacity)
        net_cfg = _net_cfg(self.cfg)
        self.policy = RPNPolicy(self.vocab, net_cfg).to(self.cfg.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self._n_observed = 0
        self.last_validity_rate = 1.0
        self._torch_rng = torch.Generator(device=self.cfg.device)
        self._torch_rng.manual_seed(seed)
        # Greedy-baseline bookkeeping (paired at propose, resolved in observe).
        self._pair_greedy: Dict[str, Expr] = {}
        self._greedy_rewards: Dict[str, float] = {}
        self._greedy_baseline_ema: float = 0.0

    # ------------------------------------------------------------------ train
    def _encode_traj(self, traj: Trajectory) -> List[int]:
        toks = rpn_to_expr_tokens(traj.rpn)
        ids: List[int] = []
        for t in toks:
            if t not in self.vocab.token_to_id:
                try:
                    v = float(t)
                    nearest = min(self.vocab.const_values, key=lambda c: abs(c - v))
                    t = f"{nearest:g}"
                except ValueError:
                    continue
            if t in self.vocab.token_to_id:
                ids.append(self.vocab.token_to_id[t])
        return ids + [self.vocab.eos_id]

    def _ga_pool(self) -> List[Trajectory]:
        return [t for t in self.buffer.data if t.origin != "injected"]

    def _train_bc_step(self) -> float:
        """Reward-weighted BC on top-quantile GA trajectories only."""
        pool = self._ga_pool()
        if not pool:
            return 0.0
        thr = np.quantile([t.reward for t in pool], 1 - self.cfg.top_quantile)
        top = [t for t in pool if t.reward >= thr]
        trajs = top or pool
        n = min(self.cfg.batch_size, len(trajs))
        idx = self.np_rng.choice(len(trajs), n, replace=False)
        trajs = [trajs[i] for i in idx]
        rewards = np.array([t.reward for t in trajs], dtype=float)
        w = rewards - rewards.min() + 1e-6
        w = w / w.sum()
        seqs: List[List[int]] = []
        weights: List[float] = []
        for traj, wt in zip(trajs, w):
            ids = self._encode_traj(traj)
            if len(ids) >= 2:
                seqs.append(ids)
                weights.append(float(wt))
        if not seqs:
            return 0.0
        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        x_batch = torch.full((B, max_len - 1), self.vocab.pad_id,
                             dtype=torch.long, device=self.cfg.device)
        y_batch = torch.full((B, max_len - 1), self.vocab.pad_id,
                             dtype=torch.long, device=self.cfg.device)
        for i, ids in enumerate(seqs):
            n = len(ids) - 1
            x_batch[i, :n] = torch.tensor(ids[:-1], dtype=torch.long,
                                            device=self.cfg.device)
            y_batch[i, :n] = torch.tensor(ids[1:], dtype=torch.long,
                                            device=self.cfg.device)
        logits, _ = self.policy(x_batch)
        logp = F.log_softmax(logits, dim=-1)
        nll = -(logp.gather(2, y_batch.unsqueeze(-1)).squeeze(-1))
        pad_mask = (y_batch != self.vocab.pad_id).float()
        per_seq = (nll * pad_mask).sum(dim=1) / pad_mask.sum(dim=1).clamp(min=1)
        w_t = torch.tensor(weights, dtype=torch.float, device=self.cfg.device)
        loss = (per_seq * w_t).sum()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        return float(loss.detach())

    def _buffer_reward(self, expr: Expr) -> Optional[float]:
        key = expr.key()
        if key in self._greedy_rewards:
            return self._greedy_rewards[key]
        best: Optional[float] = None
        for t in self.buffer.data:
            if t.expr.key() == key:
                if best is None or t.reward > best:
                    best = t.reward
        return best

    def _update_greedy_ema(self, reward: float) -> None:
        a = self.cfg.greedy_baseline_ema
        self._greedy_baseline_ema = a * self._greedy_baseline_ema + (1 - a) * reward

    def _greedy_baseline_reward(self, traj: Trajectory) -> float:
        """Action-greedy baseline r(bar_a) per QFR Eq. (8)."""
        key = traj.expr.key()
        greedy = self._pair_greedy.pop(key, None)
        if greedy is None:
            depth = max(1, min(traj.expr.depth, self.max_depth))
            toks = self._decode_greedy_subtree(depth)
            greedy = self._tokens_to_expr(toks)
        if greedy is None:
            return self._greedy_baseline_ema
        r_g = self._buffer_reward(greedy)
        if r_g is not None:
            self._update_greedy_ema(r_g)
            return r_g
        return self._greedy_baseline_ema

    def _train_reinforce_step(self, batch: Sequence[Trajectory]) -> float:
        """On-policy REINFORCE on injected samples with greedy baseline."""
        own = [t for t in batch if t.origin == "injected"]
        if not own:
            return 0.0
        loss = torch.tensor(0.0, device=self.cfg.device)
        ent_bonus = torch.tensor(0.0, device=self.cfg.device)
        n_used = 0
        for traj in own:
            ids = self._encode_traj(traj)
            if len(ids) < 2:
                continue
            r_greedy = self._greedy_baseline_reward(traj)
            adv = float(traj.reward - r_greedy)
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.cfg.device)
            logits, _ = self.policy(x)
            logp = F.log_softmax(logits, dim=-1)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=self.cfg.device)
            lp = logp.gather(2, y.unsqueeze(-1)).squeeze(-1).sum()
            loss = loss - adv * lp
            probs = logp.exp()
            ent = -(probs * logp).sum(dim=-1).mean()
            ent_bonus = ent_bonus + ent
            n_used += 1
        if n_used == 0:
            return 0.0
        total = (self.cfg.reinforce_weight * loss
                 - self.cfg.entropy_coef * ent_bonus / n_used)
        self.optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        return float(total.detach())

    def observe(self, batch: Sequence[Trajectory]) -> None:
        if not batch:
            return
        for t in batch:
            self._greedy_rewards[t.expr.key()] = t.reward
        self.buffer.add(batch)
        self._n_observed += len(batch)
        if len(self.buffer) < self.cfg.min_observations // 2:
            return
        for _ in range(self.cfg.train_batches):
            self._train_bc_step()
        self._train_reinforce_step(batch)

    # ----------------------------------------------------------------- decode
    def _pick_token(self, logits: "torch.Tensor", mask: np.ndarray,
                    temperature: float) -> int:
        _require_torch()
        m = torch.tensor(mask.tolist(), dtype=torch.bool, device=logits.device)
        logits = logits.clone()
        logits[~m] = -1e9
        if temperature <= 0:
            return int(logits.argmax().item())
        probs = F.softmax(logits / temperature, dim=-1)
        return int(torch.multinomial(probs, 1, generator=self._torch_rng).item())

    def _decode_subtree(self, depth_budget: int, *,
                        context_ids: Optional[List[int]] = None,
                        temperature: Optional[float] = None,
                        greedy: bool = False) -> List[str]:
        temp = 0.0 if greedy else (
            self.cfg.temperature if temperature is None else temperature)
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
            tok_id = self._pick_token(logits[0, -1], mask, temp)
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

    def _decode_greedy_subtree(self, depth_budget: int,
                               context_ids: Optional[List[int]] = None
                               ) -> List[str]:
        return self._decode_subtree(depth_budget, context_ids=context_ids,
                                    greedy=True)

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
        ids: List[int] = []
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
            if self._n_observed >= self.cfg.min_observations:
                g_toks = self._decode_greedy_subtree(
                    max(1, min(expr.depth, self.max_depth)))
                g_expr = self._tokens_to_expr(g_toks)
                if g_expr is not None:
                    self._pair_greedy[expr.key()] = g_expr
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
