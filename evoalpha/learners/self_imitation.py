"""Self-Imitation REINFORCE learner (Agent B).

Reward-weighted behavior cloning on top-quantile buffer trajectories, plus
optional on-policy REINFORCE on injected (self-sampled) expressions.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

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


def _require_torch():
    if torch is None:
        raise ImportError(
            "SelfImitationLearner requires torch; install with "
            "pip install 'evoalpha[rl]'"
        )


@dataclass
class SILConfig:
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
    reinforce: bool = True
    reinforce_weight: float = 0.1
    entropy_coef: float = 0.01
    grad_clip: float = 1.0
    propose_max_retries: int = 8
    device: str = "cpu"


class RPNPolicy(nn.Module):
    """Token-level autoregressive policy over RPN sequences."""

    def __init__(self, vocab: Vocab, cfg: SILConfig):
        _require_torch()
        super().__init__()
        self.vocab = vocab
        self.cfg = cfg
        self.embed = nn.Embedding(vocab.size, cfg.hidden_dim, padding_idx=vocab.pad_id)
        self.gru = nn.GRU(cfg.hidden_dim, cfg.hidden_dim, cfg.n_layers,
                          batch_first=True)
        self.head = nn.Linear(cfg.hidden_dim, vocab.size)

    def forward(self, x: "torch.Tensor",
                h: Optional["torch.Tensor"] = None
                ) -> tuple["torch.Tensor", "torch.Tensor"]:
        emb = self.embed(x)
        out, h = self.gru(emb, h)
        return self.head(out), h

    def init_hidden(self, batch: int = 1) -> "torch.Tensor":
        return torch.zeros(self.cfg.n_layers, batch, self.cfg.hidden_dim,
                           device=self.cfg.device)

    def log_probs_for_sequence(self, token_ids: Sequence[int],
                             context_ids: Optional[Sequence[int]] = None
                             ) -> "torch.Tensor":
        """Teacher-forcing log-prob of ``token_ids`` (incl. trailing EOS)."""
        _require_torch()
        ctx = list(context_ids or [])
        seq = list(token_ids)
        if not seq or seq[-1] != self.vocab.eos_id:
            seq = seq + [self.vocab.eos_id]
        full = ctx + seq
        if len(full) < 2:
            return torch.tensor(0.0, device=self.cfg.device)
        x = torch.tensor([full[:-1]], dtype=torch.long, device=self.cfg.device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=self.cfg.device)
        logits, _ = self.forward(x)
        logp = F.log_softmax(logits, dim=-1)
        start = max(len(ctx) - 1, 0)
        picked = logp[0, start:, :].gather(1, y[:, start:].T).squeeze(1)
        return picked.sum()


class SelfImitationLearner:
    """Reward-weighted BC + optional REINFORCE on injected trajectories."""

    def __init__(self, n_features: int, feature_names: Sequence[str],
                 max_depth: int = 5, seed: int = 0,
                 cfg: Optional[SILConfig] = None):
        _require_torch()
        self.n_features = n_features
        self.feature_names = list(feature_names)
        self.max_depth = max_depth
        self.cfg = cfg or SILConfig(max_depth=max_depth)
        self.cfg.max_depth = max_depth
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.vocab = Vocab(self.feature_names, windows=DEFAULT_WINDOWS)
        self.buffer = ReplayBuffer(self.cfg.buffer_capacity)
        self.policy = RPNPolicy(self.vocab, self.cfg).to(self.cfg.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self._n_observed = 0
        self.last_validity_rate = 1.0
        self._torch_rng = torch.Generator(device=self.cfg.device)
        self._torch_rng.manual_seed(seed)

    # ------------------------------------------------------------------ train
    def _encode_traj(self, traj: Trajectory) -> List[int]:
        toks = rpn_to_expr_tokens(traj.rpn)
        ids = []
        for t in toks:
            if t not in self.vocab.token_to_id:
                # Unknown const  snap to nearest bucket.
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

    def _train_bc_step(self) -> float:
        trajs = self.buffer.sample(self.cfg.batch_size, self.np_rng,
                                   top_quantile=self.cfg.top_quantile)
        if not trajs:
            return 0.0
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

    def _train_reinforce_step(self, batch: Sequence[Trajectory]) -> float:
        if not self.cfg.reinforce:
            return 0.0
        own = [t for t in batch if t.origin == "injected"]
        if not own:
            return 0.0
        rewards = np.array([t.reward for t in own], dtype=float)
        baseline = rewards.mean()
        loss = torch.tensor(0.0, device=self.cfg.device)
        ent_bonus = torch.tensor(0.0, device=self.cfg.device)
        for traj, r in zip(own, rewards):
            ids = self._encode_traj(traj)
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.cfg.device)
            logits, _ = self.policy(x)
            logp = F.log_softmax(logits, dim=-1)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=self.cfg.device)
            lp = logp.gather(2, y.unsqueeze(-1)).squeeze(-1).sum()
            adv = float(r - baseline)
            loss = loss - adv * lp
            probs = logp.exp()
            ent = -(probs * logp).sum(dim=-1).mean()
            ent_bonus = ent_bonus + ent
        if loss == 0:
            return 0.0
        total = (self.cfg.reinforce_weight * loss
                 - self.cfg.entropy_coef * ent_bonus / max(len(own), 1))
        self.optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        return float(total.detach())

    def observe(self, batch: Sequence[Trajectory]) -> None:
        if not batch:
            return
        self.buffer.add(batch)
        self._n_observed += len(batch)
        if len(self.buffer) < self.cfg.min_observations // 2:
            return
        for _ in range(self.cfg.train_batches):
            self._train_bc_step()
        self._train_reinforce_step(batch)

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
