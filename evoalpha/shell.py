"""The ERL shell: population + shared buffer + policy injection.

This file is the paper's core claim made executable:
    "an evolutionary shell improves ANY sequence generator"
so it must contain zero learner-specific logic. Running with
`shell.enabled = False` degenerates to the bare learner (the control arm
of the 2x3 matrix) while keeping evaluation budget accounting identical.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .interfaces import AlphaGenerator, Evaluator, Trajectory
from .population import Population, crossover, random_mutation, truncate_subtree
from .buffer import ReplayBuffer
from .archive import EliteArchive
from .rewards import CompositeReward


@dataclass
class ShellConfig:
    enabled: bool = True              # False => bare-learner control arm
    pop_size: int = 300
    offspring_per_gen: int = 200
    policy_samples_per_gen: int = 100
    inject_k: int = 20                # elites from policy -> population
    train_batches_per_gen: int = 8
    batch_size: int = 256
    # policy-as-mutation schedule: prob of policy-guided vs random mutation
    p_policy_mut_start: float = 0.2
    p_policy_mut_end: float = 0.8
    total_generations: int = 500
    eval_budget: int = 300_000        # hard cap on expression evaluations
    seed: int = 0


class ERLShell:
    def __init__(self, gen: AlphaGenerator, ev: Evaluator, cfg: ShellConfig,
                 reward: CompositeReward, logger=None):
        self.gen, self.ev, self.cfg = gen, ev, cfg
        self.reward = reward
        self.pop = Population(cfg.pop_size)
        self.buffer = ReplayBuffer(capacity=200_000)
        self.archive = EliteArchive(corr_threshold=0.7)
        self.evals_used = 0
        self.rng = random.Random(cfg.seed)
        self.log = logger

    # ------------------------------------------------------------------
    def _evaluate(self, trajs: list[Trajectory], generation: int) -> list[Trajectory]:
        """Fill in rewards; single place where the eval budget is spent."""
        raw = self.ev.evaluate([t.expr for t in trajs])
        self.evals_used += len(trajs)
        for t, r in zip(trajs, raw):
            t.reward, t.parts = self.reward(t.expr, r, self.archive, generation)
        self.buffer.add(trajs)
        return trajs

    def _p_policy_mut(self, generation: int) -> float:
        c = self.cfg
        frac = min(1.0, generation / max(1, c.total_generations))
        return c.p_policy_mut_start + frac * (c.p_policy_mut_end - c.p_policy_mut_start)

    # ------------------------------------------------------------------
    def run_generation(self, g: int) -> dict:
        c = self.cfg
        metrics = {}

        # (1) GA-side production ----------------------------------------
        if c.enabled:
            offspring: list[Trajectory] = []
            p_pm = self._p_policy_mut(g)
            while len(offspring) < c.offspring_per_gen:
                pa, pb = self.pop.select_pair(self.rng)
                child = crossover(pa, pb, self.rng)          # same-depth, root-gene aware
                if self.rng.random() < p_pm:
                    try:                                      # policy-as-mutation
                        prefix = truncate_subtree(child, self.rng)
                        traj = self.gen.complete(prefix, temperature=1.0)
                        traj.origin = "mutation"
                    except NotImplementedError:
                        traj = random_mutation(child, self.rng)
                else:
                    traj = random_mutation(child, self.rng)
                offspring.append(traj)
            offspring = self._evaluate(offspring, g)

            # (2) survival: parent-offspring replacement (AutoAlpha) ------
            self.pop.parent_offspring_replace(offspring)
            metrics["mutation_win_rate"] = self.pop.last_replace_rate

        # (3) RL-side learning -------------------------------------------
        for _ in range(c.train_batches_per_gen):
            batch = self.buffer.sample_prioritized(c.batch_size)
            if batch:
                metrics.update(self.gen.train_step(batch))

        # (4) policy sampling (+ injection if shell enabled) --------------
        n = c.policy_samples_per_gen
        samples = self._evaluate(self.gen.sample(n), g)
        if c.enabled:
            elites = sorted(samples, key=lambda t: -t.reward)[: c.inject_k]
            self.pop.parent_offspring_replace(elites)         # policy competes too
            metrics["inject_survival"] = self.pop.last_replace_rate

        # (5) elite archiving ---------------------------------------------
        pool = (self.pop.members if c.enabled else samples)
        admitted = self.archive.try_admit(pool, self.ev)
        metrics.update(dict(
            archived=len(self.archive), admitted=admitted,
            evals=self.evals_used, best_reward=self.buffer.best_reward,
        ))
        if self.log:
            self.log(g, metrics)
        return metrics

    def run(self):
        g = 0
        while self.evals_used < self.cfg.eval_budget and g < self.cfg.total_generations:
            self.run_generation(g)
            g += 1
        return self.archive
