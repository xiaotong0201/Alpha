"""Elite archive Z. Admission rule (Agent B):
1) train-IC above rolling threshold (e.g. archive median once |Z|>=20),
2) VALIDATION-period IC > 0 (overfitting gate — uses evaluator's valid split),
3) max |mutual_ic| vs all current members < corr_threshold (0.7, AutoAlpha).
Final output: linear combiner over Z (interpretable) and optional LightGBM.
Archive updates change Novelty for everyone afterwards — that's intended.
"""
from __future__ import annotations


class EliteArchive:
    def __init__(self, corr_threshold: float = 0.7):
        self.corr_threshold = corr_threshold
        self._members = []   # list[Trajectory]

    def exprs(self):
        return [t.expr for t in self._members]

    def try_admit(self, candidates, evaluator) -> int:
        raise NotImplementedError  # TODO(Agent B)

    def __len__(self):
        return len(self._members)
