"""Composite reward: R = IC_train + lam1(g)*Novelty + lam2*Stability.

Novelty(alpha, Z) = 1 - max_{z in Z} |mutual_ic(alpha, z)|   (AlphaSAGE Eq.13)
Stability          = rolling-window ICIR on the TRAIN period only.
lam1 follows a linear decay schedule (AlphaSAGE ablation: linear > constant).

DISCIPLINE: this module may only ever receive train-period statistics.
Validation IC is used by archive admission, test IC only in final backtest.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RewardConfig:
    lam_novelty_start: float = 0.3
    lam_novelty_end: float = 0.05
    lam_stability: float = 0.1
    total_generations: int = 500


class CompositeReward:
    def __init__(self, cfg: RewardConfig, evaluator):
        self.cfg, self.ev = cfg, evaluator

    def _lam1(self, g: int) -> float:
        c = self.cfg
        frac = min(1.0, g / max(1, c.total_generations))
        return c.lam_novelty_start + frac * (c.lam_novelty_end - c.lam_novelty_start)

    def __call__(self, expr, raw: dict, archive, generation: int):
        if not raw.get("valid", False):
            return -0.1, {"invalid": True}
        ic = abs(raw["ic"])
        nov = 1.0
        if len(archive) > 0:
            nov = 1.0 - max(self.ev.mutual_ic(expr, archive.exprs()), default=0.0)
        stab = raw.get("icir", 0.0)
        r = ic + self._lam1(generation) * nov + self.cfg.lam_stability * stab
        return r, {"ic": ic, "novelty": nov, "stability": stab}
