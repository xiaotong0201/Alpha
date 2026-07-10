"""EvoAlpha ERL engine.

Per generation:
  1. GA production  : tournament-select parent pairs -> same-depth crossover;
                      each child mutated w.p. mut_rate. Mutation uses the
                      learner's ``complete`` w.p. p_policy(t) (linear ramp),
                      else random subtree regen.
  2. Survival       : parent-offspring replacement + signature dedup.
  3. Buffer         : all evaluated trajectories (any origin) enter the buffer.
  4. Learner update : learner.observe(new trajectories).
  5. Injection      : learner.propose(k) -> compete-in (ERL fuse: a collapsed
                      learner's proposals die against a diverse population).
  6. Archiving      : elites pass IC + mutual-corr gates; archive shifts the
                      novelty reward for everyone afterwards.

The engine is learner-agnostic: pass any object satisfying learners.base.Learner.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from .eval.reward import CompositeReward, EvalResult, Evaluator, RewardConfig
from .expr.ast import Expr, random_expr
from .learners.base import Learner, RandomLearner, ReplayBuffer, Trajectory
from .population.genetic import crossover, mutate
from .population.population import Archive, Individual, Population


@dataclass
class EngineConfig:
    pop_size: int = 200
    n_generations: int = 100
    pairs_per_gen: int = 60          # crossover pairs per generation
    mut_rate: float = 0.4            # per-child mutation probability
    inject_frac: float = 0.08        # learner proposals / pop_size per gen
    # policy-as-mutation schedule: p ramps p_start -> p_end over ramp_gens
    p_policy_start: float = 0.2
    p_policy_end: float = 0.8
    p_policy_ramp_gens: int = 60
    # initialization (AutoAlpha warm start): sample K*pop, keep top 1/K
    init_depth_max: int = 3
    warm_start_K: int = 5
    max_depth: int = 5
    seed: int = 0
    verbose: bool = True


@dataclass
class GenLog:
    generation: int
    n_evals: int
    pop_best_ic: float
    pop_mean_ic: float
    n_elites: int
    archive_best_ic: float
    replaced: int
    injected: int
    mut_beats_parent: float   # diagnostic: mutation efficacy
    wall_time: float


class Engine:
    def __init__(self, evaluator: Evaluator, learner: Learner,
                 feature_names: Sequence[str],
                 cfg: EngineConfig = EngineConfig(),
                 reward_cfg: RewardConfig = RewardConfig(),
                 archive: Optional[Archive] = None):
        self.ev = evaluator
        self.learner = learner
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)
        self.feature_names = list(feature_names)
        self.n_features = len(feature_names)
        self.reward = CompositeReward(reward_cfg)
        self.pop = Population(cfg.pop_size, rng=self.rng)
        self.archive = archive or Archive()
        self.buffer = ReplayBuffer()
        self.logs: List[GenLog] = []
        self._gen = 0

    # ------------------------------------------------------------------ utils
    def _make_individual(self, expr: Expr, origin: str) -> Individual:
        res = self.ev.evaluate(expr)
        r, comps = self.reward(res, self.archive, self._gen)
        ind = Individual(expr, res, r, origin)
        self.buffer.add([Trajectory(expr, expr.to_rpn(), r, comps, origin,
                                    self._gen)])
        return ind

    def _p_policy(self) -> float:
        c = self.cfg
        frac = min(self._gen / max(c.p_policy_ramp_gens, 1), 1.0)
        return c.p_policy_start + frac * (c.p_policy_end - c.p_policy_start)

    # ------------------------------------------------------------------ init
    def initialize(self) -> None:
        """AutoAlpha warm start: oversample K x pop_size shallow expressions,
        keep the top 1/K by reward."""
        c = self.cfg
        cands: List[Individual] = []
        for _ in range(c.warm_start_K * c.pop_size):
            d = self.rng.randint(1, c.init_depth_max)
            e = random_expr(d, self.n_features, self.rng, self.feature_names)
            cands.append(self._make_individual(e, "init"))
        cands.sort(key=lambda i: i.reward, reverse=True)
        for ind in cands:
            if len(self.pop.members) >= c.pop_size:
                break
            self.pop.seed(ind)
        for ind in self.pop.members:
            self.archive.try_add(ind)

    # ------------------------------------------------------------------ step
    def step(self) -> GenLog:
        c = self.cfg
        t0 = time.time()
        replaced = injected = 0
        mut_trials = mut_wins = 0
        p_pol = self._p_policy()
        new_trajs_start = len(self.buffer)

        # 1-2. GA production + survival
        for _ in range(c.pairs_per_gen):
            pa, pb = self.pop.tournament(), self.pop.tournament()
            if pa is pb:
                continue
            pair = crossover(pa.expr, pb.expr, self.rng)
            if pair is None:
                continue
            children: List[Individual] = []
            for ch in pair:
                if self.rng.random() < c.mut_rate:
                    completer = (self.learner.complete
                                 if self.rng.random() < p_pol else None)
                    parent_reward = max(pa.reward, pb.reward)
                    ch = mutate(ch, self.n_features, self.rng,
                                self.feature_names, completer)
                    if ch.depth > c.max_depth:
                        continue
                    ind = self._make_individual(ch, "mutation")
                    mut_trials += 1
                    mut_wins += int(ind.reward > parent_reward)
                else:
                    if ch.depth > c.max_depth:
                        continue
                    ind = self._make_individual(ch, "crossover")
                children.append(ind)
            replaced += self.pop.parent_offspring_replace([pa, pb], children)
            for ind in children:
                self.archive.try_add(ind)

        # 4. learner update on this generation's fresh trajectories
        self.learner.observe(self.buffer.data[new_trajs_start:])

        # 5. injection
        k = max(1, int(c.inject_frac * c.pop_size))
        for e in self.learner.propose(k):
            if e.depth > c.max_depth:
                continue
            ind = self._make_individual(e, "injected")
            if self.pop.inject(ind):
                injected += 1
            self.archive.try_add(ind)

        self._gen += 1
        ps, ars = self.pop.stats(), self.archive.stats()
        log = GenLog(self._gen, self.ev.n_evals, ps.get("best_ic", 0),
                     ps.get("mean_ic", 0), ars["n_elites"], ars["best_ic"],
                     replaced, injected,
                     mut_wins / mut_trials if mut_trials else 0.0,
                     time.time() - t0)
        self.logs.append(log)
        if c.verbose and self._gen % 10 == 0:
            print(f"[gen {log.generation:4d}] evals={log.n_evals:6d} "
                  f"pop_best_ic={log.pop_best_ic:.4f} "
                  f"elites={log.n_elites:3d} arch_best={log.archive_best_ic:.4f} "
                  f"mut_win={log.mut_beats_parent:.2f} inj={log.injected}")
        return log

    def run(self) -> Archive:
        if not self.pop.members:
            self.initialize()
        for _ in range(self.cfg.n_generations):
            self.step()
        return self.archive
