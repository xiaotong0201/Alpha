# Agent B — Evolution Core

Implement the TODOs in `population.py`, `buffer.py`, `archive.py` exactly per
their docstring contracts. Key details:

- Crossover operates on AlphaGen expression trees; enforce same-depth subtree
  exchange and max-depth cap (config, default 6). Prefer root-gene swaps.
- `truncate_subtree`: pick a random internal node, remove its subtree, return
  the RPN prefix such that any valid completion yields a well-formed expression.
  Write a property-based test (hypothesis lib): prefix + random valid completion
  always parses.
- Parent-offspring replacement must record `last_replace_rate`
  (= fraction of offspring that beat their parents) — this is the
  "mutation win rate" diagnostic used to tune the policy-mutation schedule.
- Archive admission per archive.py docstring; expose admitted/rejected counters.

## Acceptance
- `pytest tests/test_evolution.py` green; 10k crossover+mutation ops < 5s.
- A 200-generation smoke run with a RandomGenerator stub (uniform valid RPN
  sampler — write it in tests/stubs.py) produces a non-empty archive with
  pairwise mutual-IC < 0.7 verified.
