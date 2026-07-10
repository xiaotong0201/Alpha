"""Population management and elite archive.

- Parent-offspring replacement (AutoAlpha / steady-state GA): offspring only
  compete with their own parents, preventing a single genotype from taking
  over the whole population (premature convergence).
- Signature-based dedup: near-duplicate individuals (signature corr > thresh)
  are rejected at admission, playing the role of AutoAlpha's PCA-QD "keep
  away from explored areas".
- Elite Archive: quality + diversity gate (IC threshold, pairwise mutual corr
  < 0.7 per AutoAlpha's diversity criterion). The archive also serves the
  novelty term of the composite reward and is the final deliverable that the
  combiner consumes.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..eval.metrics import mutual_corr, signature_corr
from ..eval.reward import EvalResult
from ..expr.ast import Expr


@dataclass
class Individual:
    expr: Expr
    result: EvalResult
    reward: float
    origin: str = "init"     # init | crossover | mutation | policy | injected
    age: int = 0


class Population:
    def __init__(self, capacity: int, dup_thresh: float = 0.95,
                 rng: Optional[random.Random] = None):
        self.capacity = capacity
        self.dup_thresh = dup_thresh
        self.members: List[Individual] = []
        self.rng = rng or random.Random(0)

    # -- admission ------------------------------------------------------------
    def _is_duplicate(self, ind: Individual) -> bool:
        if not ind.result.valid:
            return False
        for m in self.members:
            if m.result.valid and signature_corr(
                    m.result.signature, ind.result.signature) > self.dup_thresh:
                return True
        return False

    def seed(self, ind: Individual) -> bool:
        if len(self.members) >= self.capacity or self._is_duplicate(ind):
            return False
        self.members.append(ind)
        return True

    def parent_offspring_replace(self, parents: List[Individual],
                                 offspring: List[Individual]) -> int:
        """Offspring replace their own parents iff the best offspring beats
        the best parent. Returns number of replacements."""
        if not offspring:
            return 0
        best_off = max(offspring, key=lambda i: i.reward)
        if self._is_duplicate(best_off):
            return 0
        best_par = max(parents, key=lambda i: i.reward)
        if best_off.reward <= best_par.reward:
            return 0
        # replace the *worst* parent to keep gene copies unique
        worst = min(parents, key=lambda i: i.reward)
        idx = self.members.index(worst)
        self.members[idx] = best_off
        return 1

    def inject(self, ind: Individual) -> bool:
        """Learner-proposed individual competes against a random incumbent
        (ERL policy injection). Admitted only if strictly better and novel."""
        if not ind.result.valid or self._is_duplicate(ind):
            return False
        if len(self.members) < self.capacity:
            self.members.append(ind)
            return True
        rival = self.rng.choice(self.members)
        if ind.reward > rival.reward:
            self.members[self.members.index(rival)] = ind
            return True
        return False

    # -- selection ------------------------------------------------------------
    def tournament(self, k: int = 3) -> Individual:
        cands = self.rng.sample(self.members, min(k, len(self.members)))
        return max(cands, key=lambda i: i.reward)

    def stats(self) -> dict:
        if not self.members:
            return {}
        ics = [m.result.ic for m in self.members]
        return {"size": len(self.members),
                "best_ic": max(ics), "mean_ic": float(np.mean(ics))}


class Archive:
    """Elite set with quality + diversity gates."""

    def __init__(self, ic_threshold: float = 0.02, corr_threshold: float = 0.7,
                 max_size: int = 100):
        self.ic_threshold = ic_threshold
        self.corr_threshold = corr_threshold
        self.max_size = max_size
        self.members: List[Individual] = []

    def novelty(self, res: EvalResult) -> float:
        """AlphaSAGE novelty: 1 - max |corr| against archive (1 if empty)."""
        if not self.members or not res.valid:
            return 1.0
        worst = max(abs(signature_corr(res.signature, m.result.signature))
                    for m in self.members)
        return 1.0 - worst

    def try_add(self, ind: Individual) -> bool:
        res = ind.result
        # |IC|: a reliably negative-IC alpha is as useful as a positive one
        # (flip its sign at portfolio time).
        if not res.valid or abs(res.ic) < self.ic_threshold:
            return False
        for m in self.members:
            if abs(mutual_corr(res.values, m.result.values)) >= self.corr_threshold:
                # keep the better of the correlated pair
                if abs(res.ic) > abs(m.result.ic):
                    self.members[self.members.index(m)] = ind
                    return True
                return False
        self.members.append(ind)
        if len(self.members) > self.max_size:
            self.members.sort(key=lambda i: abs(i.result.ic), reverse=True)
            self.members = self.members[: self.max_size]
        return True

    def diversity(self) -> float:
        """Mean pairwise |mutual corr| among elites (lower = more diverse)."""
        n = len(self.members)
        if n < 2:
            return 0.0
        tot, cnt = 0.0, 0
        for i in range(n):
            for j in range(i + 1, n):
                tot += abs(mutual_corr(self.members[i].result.values,
                                       self.members[j].result.values))
                cnt += 1
        return tot / cnt

    def stats(self) -> dict:
        return {"n_elites": len(self.members),
                "best_ic": max((abs(m.result.ic) for m in self.members), default=0.0),
                "diversity": self.diversity() if len(self.members) <= 40 else -1}
