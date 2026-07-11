# EvoAlpha — Project Status

**Date:** 2026-07-11  
**Authoritative orchestration snapshot.** Supersedes ad-hoc branch notes; update this file when gates, branches, or deliverables change.

---

## Goal

EvoAlpha tests whether an **evolutionary shell** (population + shared replay buffer + policy injection + policy-as-mutation) improves **any** sequence generator for formulaic alpha mining. The experiment matrix is `{REINFORCE-SIL, QFR, GFlowNet, frozen-LLM-mutator} × {bare, +shell}` on CSI300 under a **hard shared evaluation budget** (`Evaluator.n_evals`). Phase 1 is complete for the synthetic skeleton (133 tests, planted-signal recovery, crossover-dividend ~21× on synthetic). Real-data phase is in progress: data and guardrails largely landed; learners and matrix runner are partially built across branches with most work **uncommitted**.

---

## Agent deliverable matrix

| Agent | Branch | Status | Key files | Tests |
|-------|--------|--------|-----------|-------|
| **A — Data** | `infra` | **DONE** (uncommitted) | `evoalpha/data/qlib_adapter.py`, `evoalpha/eval/torch_executor.py`, `configs/data_csi300.yaml`, `scripts/build_cn_data_rolling.py` | +12 (`test_qlib_adapter.py`) |
| **B — Self-Imitation** | `gen-sil` | **PARTIAL** | On `gen-gfn` only: `evoalpha/learners/self_imitation.py`, `evoalpha/learners/common.py`; `experiments/run_sil_synthetic.py`, `runs/sil_vs_random.csv` (uncommitted, **module missing on `gen-llm`**) | +5 (`test_self_imitation.py`, uncommitted) |
| **C1 — GFlowNet** | `gen-gfn` | **DONE** (committed, pushed) | `evoalpha/learners/gflownet.py`, `experiments/run_gfn_synthetic.py`, `runs/gfn_synthetic*.csv` | +6 (`test_gflownet.py` on branch) |
| **C2 — QFR** | `gen-qfr` | **PARTIAL** (uncommitted) | `evoalpha/learners/qfr.py`, `experiments/run_qfr_synthetic.py` | +7 (`test_qfr.py`) |
| **C3 — LLM mutator** | `gen-llm` ? current | **PARTIAL** (uncommitted) | `evoalpha/learners/llm_mutator.py`, `evoalpha/learners/llm_parse.py` | +35 (`test_llm_mutator.py`, incl. 15 parametrized) |
| **D — Experiments** | `exp` (missing) | **PARTIAL** | Stubs: `scripts/aggregate.py`, `scripts/backtest.py`, `scripts/deflate.py`; skeleton `experiments/crossover_dividend.py`. **Missing:** `scripts/run_matrix.py` | 0 dedicated |
| **E — Guardrails** | `guard` | **PARTIAL** — E1 **FAIL** | `docs/alphasage_repro.md`, `docs/alphasage_repro_results.json`, `scripts/alphasage_repro.py`, `scripts/run_e1_remote.sh` | +17 (`test_leakage.py` ×7, `test_budget.py` ×4, `test_e4_stats.py` ×6) |

### Test inventory

| Layer | Count | Notes |
|-------|-------|-------|
| Skeleton (committed) | **133** | `test_ast_rpn`, `test_engine_smoke`, `test_genetic`, `test_metrics` (parametrized seeds) |
| Uncommitted additions | **+76** | A +12, B +5, C2 +7, C3 +35, E +17 |
| On `gen-gfn` branch only | **+6** | `test_gflownet.py` |
| **Working-tree total** | **~209** | Requires merging branches + restoring `self_imitation.py`; pytest segfaults in sandbox (torch); run locally in `.venv` |

### Branch commit map

| Branch | Tip | Remote | Notes |
|--------|-----|--------|-------|
| `main` | `e03d95b` skeleton | — | Baseline |
| `infra` | `e03d95b` | — | A work uncommitted |
| `gen-sil` | `e03d95b` | — | B code lives on `gen-gfn`, not this branch |
| **`gen-gfn`** | **`b519305`** | **`origin/gen-gfn`** | **Only pushed branch**; SIL + GFN + common |
| `gen-qfr` | `e03d95b` | — | C2 uncommitted |
| **`gen-llm`** | `e03d95b` | — | **Current checkout**; C3 uncommitted |
| `guard` | `e03d95b` | — | E docs/tests uncommitted |
| `exp` | — | — | **Not created** |

---

## Data status

### qlib bundles

| Source | Path | Calendar | Status |
|--------|------|----------|--------|
| **cn_data v1** (legacy) | `~/.qlib/qlib_data/cn_data` | ? 2020-09-25 | Superseded; vendor loader breaks on v1 |
| **cn_data_rolling** | `data/qlib_data/cn_data_rolling` | 1990-12-19 ? **2026-07-10** | **Complete — 542/542 CSI300 stocks** (baostock) |
| EvoAlpha cache | `data_cache/csi300/` | per horizon | Built on first adapter load |

Build logs: `data/baostock_build.log`, `data/baostock_build_resume.log`. Builder: `scripts/build_cn_data_rolling.py`.

### Paper splits (`configs/data_csi300.yaml`)

Aligned with AlphaSAGE `run_adaptive_combination --train_end_year 2020`:

| Split | Period | Shape (T, N, F) | Verified |
|-------|--------|-----------------|----------|
| Train | 2008-01-02 .. 2020-12-31 | (3164, 690, 6) | 2026-07-11 |
| Valid | 2021-01-04 .. 2021-12-31 | (243, 690, 6) | 2026-07-11 |
| Test | 2022-01-04 .. 2024-12-31 | (726, 690, 6) | 2026-07-11 |

Features: open, high, low, close, volume, vwap. Horizons: {1, 5, 10, 20}. N=690 is CSI300 union over window; ~460–523 active/day.

---

## E1 gate (AlphaSAGE reproduction)

**Verdict: FAIL** - paper-aligned rerun completed; SR mean is within tolerance but IC remains below the paper tolerance band.

Full report: `docs/alphasage_repro.md` · Machine-readable: `docs/alphasage_repro_results.json`

### Non-PDM vs PDM (test 2022–2024, seed 0)

| Metric | Paper | Tolerance (±20%) | Non-PDM E1 | PDM rerun |
|--------|-------|------------------|------------|-----------|
| IC | 0.079 | 0.063–0.095 | **0.0498** FAIL | **0.0254** FAIL |
| RIC | 0.094 | — | 0.0587 | 0.0331 |
| ICIR | 0.496 | — | 0.3280 | 0.1534 |
| Ret Sharpe | 1.71 | 1.37–2.05 | **0.8466** FAIL | **0.2534** FAIL |

Paper-aligned rerun completed on `evoalpha-gpu`: Stage 1 train=2010-2020, monitor=2021, 20k episodes, seeds {0,1,2,3,4}; Stage 2 n_factors {20,50}. Best IC 0.0610 is still below the 0.0632 tolerance floor; SR mean 1.377/1.407 is inside tolerance.

**Root cause (ranked):** (1) paper-source split mismatch was real and is now fixed in the rerun, but Stage-1 pools still underperform paper IC; (2) possible cn_data_rolling universe/adjustment differences vs paper; (3) vendor code/undisclosed protocol details; (4) seed variance; (5) Stage-2 n_factors has little effect.

Paper-aligned summary: n_factors=20 mean IC 0.0484+/-0.0097, SR 1.377+/-0.486; n_factors=50 mean IC 0.0487+/-0.0102, SR 1.407+/-0.497.

### Recalibration options

| Option | Action | When |
|--------|--------|------|
| **A - Paper-aligned rerun** | Patch remote Stage 1 to train=2010-2020 / monitor=2021; seeds {0,1,2,3,4}; 20k episodes; Stage 2 n_factors {20,50} | Best next attempt to reproduce paper numbers |
| **B — Data audit** | Compare cn_data_rolling adj/universe vs paper; StockData panel sizes (237 test vs 542 qlib instruments) | Suspect data pipeline mismatch |
| **C — Internal baseline** ? **recommended** | Use **non-PDM E1** (IC **0.0498**, SR **0.8466**) as AlphaSAGE-comparable cell; shell-vs-bare comparisons valid at matched budget | Unblock C1/D now; paper parity unverified |

---

## Git / remotes

| Item | Value |
|------|-------|
| Remote | `https://github.com/xiaotong0201/Alpha.git` |
| Pushed | **`gen-gfn` only** (`b519305` ? `origin/gen-gfn`) |
| Current branch | `gen-llm` (at skeleton commit) |
| Uncommitted | ~36 paths: all A/B/C2/C3/E work, configs, data artifacts, vendor/, scripts/, most tests |
| Modified (tracked) | `evoalpha/eval/reward.py`, `evoalpha/expr/ops.py` |
| Missing branch | `exp` |

**Integration debt:** learner code fragmented (`gen-gfn` has B+C1; C2/C3/E/A on uncommitted working tree). Merge or cherry-pick before matrix runs.

---

## Infrastructure

| Resource | Role |
|----------|------|
| **SSH `evoalpha-gpu`** | Remote GPU host (RTX 3090); E1 Stage 1+2, future matrix cells |
| Remote layout | `~/evoalpha/` — repo, `.venv`, `data/qlib_data/cn_data_rolling`, `vendor/AlphaSAGE`, `runs/` |
| Sync | `scripts/sync_to_gpu.sh` (rsync repo + ~700 MB qlib data + vendor) |
| E1 launchers | `scripts/run_e1_remote.sh` (quick seed0 launcher); `scripts/run_e1_paper_remote.sh` (paper-aligned rerun: 5 seeds, 20k episodes, Stage1 train=2010-2020) |
| Local dev | macOS; `.venv` Python 3.11; pytest/torch (segfault in some sandbox envs) |
| **Codex C3 backend** | Agent C3 LLM mutator: auto-detect `~/.codex/auth.json` + `config.toml`; HTTP or `codex exec` CLI; Anthropic fallback; offline stub for tests. No secrets in repo. |

E1 logs on GPU: `~/evoalpha/runs/e1_train_gfn.log`, `e1_stage2.log`, `e1_train_gfn_pdm.log`, `e1_stage2_pdm.log`.

---

## Critical path / next steps

```
[E1 FAIL] ??? pick recalibration (recommend C) ??? merge branches ??? Agent D matrix
                      ?
                      ??? Option B data audit (parallel, CPU)
```

1. **Decision:** Adopt **Option C** — document internal baseline (IC 0.0498 / SR 0.8466); do not compare matrix cells to paper 0.079 / 1.71.
2. **Integrate:** Merge `gen-gfn` ? working branch; restore `self_imitation.py` / `common.py`; commit A, B, C2, C3, E artifacts.
3. **Agent D:** Implement `scripts/run_matrix.py`; create `exp` branch; smoke `--cell sil+engine --budget 30000 --data synthetic`.
4. **CSI300 gate:** Rerun `experiments/crossover_dividend.py --data csi300` — decision-grade dividend verdict (synthetic ~21× already validates mechanics).
5. **Matrix (phase-1 DoD):** `python scripts/run_matrix.py --cell gfn+shell --budget 50000` on CSI300 ? efficiency-curve CSV + figure.
6. **E1 decision:** paper-aligned rerun still fails IC; recalibrate baseline or audit data/vendor protocol before using paper numbers.

---

## Where artifacts live

| Path | Contents |
|------|----------|
| `runs/` | Efficiency curves: `ga_synthetic.csv`, `sil_vs_random.csv`, `gfn_synthetic*.csv`; E1 logs on GPU under `~/evoalpha/runs/` |
| `data/` | `qlib_data/cn_data_rolling/` (542 stocks); `baostock_tmp/`, build logs |
| `data_cache/csi300/` | Cached adapter panels (per horizon) |
| `docs/` | Agent task cards (`docs/agents/*.md`), E1 report, **this file** |
| `vendor/AlphaSAGE/` | Unmodified AlphaSAGE clone; GFN pools under `data/gfn_logs/` |
| `configs/` | `data_csi300.yaml` |
| `scripts/` | Repro, sync, aggregate, backtest, deflate stubs |
| `experiments/` | Synthetic runners, `crossover_dividend.py` |

---

## Phase-1 definition of done (checklist)

- [ ] `pytest` green (~209 tests after merge)
- [ ] E1 recalibration path chosen and recorded (recommend **C**)
- [ ] Branches integrated; `exp` created
- [ ] `scripts/run_matrix.py` end-to-end on synthetic + CSI300
- [ ] Efficiency-curve figure: all matrix cells @ 50k budget
- [ ] CSI300 crossover-dividend table
- [ ] One TEST backtest via `scripts/backtest.py` only

---

## References

- Orchestration guide: `CLAUDE.md` (repo root) / `evoalpha/CLAUDE.md`
- Agent task cards: `docs/agents/A_infra.md` … `E_guardrails.md`
- E1 detail: `docs/alphasage_repro.md`
