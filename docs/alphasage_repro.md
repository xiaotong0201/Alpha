# AlphaSAGE Reproduction Report (E1 Gate)

**Branch:** `guard`  
**Date:** 2026-07-11 (updated after PDM rerun)  
**Vendor:** `vendor/AlphaSAGE` (BerkinChen/AlphaSAGE)  
**Automated probe:** `scripts/alphasage_repro.py` -> `docs/alphasage_repro_results.json`

---

## Executive summary

| Item | Result |
|------|--------|
| **Gate verdict** | **FAIL** — PDM-matched rerun regressed vs non-PDM E1; both outside ±20% vs paper |
| **Paper IC (0.079)** | Non-PDM E1: **0.0498**; PDM rerun: **0.0254** (both FAIL; tolerance 0.063–0.095) |
| **Paper SR (1.71)** | Non-PDM E1: **0.8466**; PDM rerun: **0.2534** (both FAIL; tolerance 1.37–2.05) |
| **Root cause (E1)** | Weak Stage 1 alpha pool; dependency match did not recover paper numbers |

E1 ran on `evoalpha-gpu` (2026-07-11): Stage 1 `train_gfn.py` 10k episodes seed 0 → `pool_9999.json`; Stage 2 `run_adaptive_combination.py --train_end_year 2020`. Data path `cn_data_rolling` (542/542 stocks). Protocol args match README; metrics still miss paper targets. A **PDM-matched rerun** (Python 3.11, torch 2.4.0 per vendor lockfile) completed the same day and **regressed** on test IC/RIC/SR vs the first non-PDM run. See **E1 PDM rerun** and **Recalibration options** below.

---

## Paper targets vs tolerance

From AlphaSAGE Table 1 (CSI300, adaptive combination, seed 0):

| Metric | Paper | Tolerance (+/-20%) | Non-PDM E1 | PDM rerun |
|--------|-------|-------------------|------------|-----------|
| IC | 0.079 | 0.063 - 0.095 | **0.0498** FAIL | **0.0254** FAIL |
| ICIR | 0.496 | 0.397 - 0.595 | **0.3280** FAIL | **0.1534** FAIL |
| RIC | 0.094 | 0.075 - 0.113 | **0.0587** FAIL | **0.0331** FAIL |
| RICIR | 0.583 | 0.466 - 0.700 | **0.4007** FAIL | **0.2058** FAIL |
| Ret Sharpe (SR) | 1.71 | 1.37 - 2.05 | **0.8466** FAIL | **0.2534** FAIL |
| Annual return | 7.62% | - | 3.59% (RET col) | ~1.1% (RET col) |
| Max drawdown | -17.3% | - | 17.94% | 19.02% |

Tolerance per `docs/agents/E_guardrails.md`: +/-20% on IC and SR.

---

## AlphaSAGE protocol (from README + scripts)

### Stage 1: GFN alpha mining

Script: `vendor/AlphaSAGE/train_gfn.py`

```bash
python train_gfn.py \
    --seed 0 \
    --instrument csi300 \
    --pool_capacity 50 \
    --log_freq 500 \
    --update_freq 64 \
    --n_episodes 10000 \
    --encoder_type gnn \
    --entropy_coef 0.01 \
    --entropy_temperature 1.0 \
    --mask_dropout_prob 1.0 \
    --ssl_weight 1.0 \
    --nov_weight 0.3 \
    --weight_decay_type linear \
    --final_weight_ratio 0.0
```

Hard-coded in script (not CLI):

| Parameter | Value |
|-----------|-------|
| Train panel | 2010-01-01 .. 2016-12-31 |
| In-training test monitor | 2018-01-01 .. 2020-12-31 |
| Target | `Ref(close, -20) / close - 1` |
| Qlib path | `cn_data_rolling` (placeholder `/your_path/data/qlib_data/cn_data_rolling`) |
| Seed | 0 (CLI default) |

Outputs: `data/gfn_logs/pool_50/gfn_gnn_csi300_50_0-.../pool_{episode}.json`

### Stage 2: Adaptive combination + backtest-free metrics

Script: `vendor/AlphaSAGE/run_adaptive_combination.py`

```bash
python run_adaptive_combination.py \
    --expressions_file <pool_json_from_stage1> \
    --instruments csi300 \
    --threshold_ric 0.015 \
    --threshold_ricir 0.15 \
    --chunk_size 400 \
    --window inf \
    --n_factors 20 \
    --cuda 0 \
    --train_end_year 2020 \
    --seed 0
```

Split logic (`train_end_year=2020`):

| Split | Period |
|-------|--------|
| Train (for rolling factor selection) | 2010 .. 2020-12-31 |
| Validation | 2021 |
| **Test (paper numbers)** | **2022-01-01 .. 2024-12-31** |

Metrics printed: IC, ICIR, RIC, RICIR, RET, RET_SR (top-20% long-only daily return Sharpe), MDD.

---

## Data availability

### What we have

| Source | Path | Calendar end | Notes |
|--------|------|--------------|-------|
| qlib cn_data v1 | `~/.qlib/qlib_data/cn_data` | **2020-09-25** | Legacy Microsoft bundle |
| **cn_data_rolling** | `data/qlib_data/cn_data_rolling` | **2026-07-10** | **Complete** — 542/542 CSI300 stocks (baostock) |
| EvoAlpha cache | `data_cache/csi300/...` | 2024-12-31 (test split) | Built from cn_data_rolling + paper splits |

### What AlphaSAGE expects

| Source | Path | Purpose |
|--------|------|---------|
| cn_data_rolling | `data/qlib_data/cn_data_rolling` | Forward-adjusted rolling universe via baostock |
| Extended calendar | Through **2024-12-31** | Paper test window |

Build instructions: `vendor/AlphaSAGE/src/data_collection/fetch_baostock_data.py` (baostock download + qlib dump).

### Gap analysis (resolved 2026-07-11)

```
Paper test:     |---------------- 2022 .. 2024 ----------------|
cn_data v1:     |======= 1999 .. 2020-09 =======|  (legacy; no longer used)
cn_data_rolling:|================================ 1990 .. 2026-07-10 =====>|
```

EvoAlpha adapter (`configs/data_csi300.yaml`) now loads paper-aligned splits from cn_data_rolling:

| Split | Period | Verified shapes (2026-07-11) |
|-------|--------|------------------------------|
| Train | 2008-01-02 .. 2020-12-31 | (3164, 690, 6) |
| Valid | 2021-01-04 .. 2021-12-31 | (243, 690, 6) |
| Test | 2022-01-04 .. 2024-12-31 | (726, 690, 6) |

N=690 is qlib CSI300 instrument union over the query window; active stocks/day ~460—523.

---

## Reproduction attempt log

### Environment

- OS: macOS (darwin), Python 3.11
- Branch: `guard`
- qlib: 0.9.7 (pyqlib in evoalpha `.venv`)
- Installed for probe: `torchgfn`, `torch-geometric` (Stage 1 not attempted - blocked earlier)
- GPU: Not used (macOS CPU); paper likely used CUDA

### Blocker 1: cn_data_rolling missing

All AlphaSAGE scripts hard-code `cn_data_rolling`. Only `cn_data` v1 present locally.

### Blocker 2: StockData loader fails on cn_data v1

```
ValueError: cannot reshape array of size 4840845 into shape (6,543)
```

Root cause: `alphagen_qlib/stock_data.py` does `df.stack().unstack(level=1)` on QlibDataLoader output. With qlib 0.9.7 + cn_data v1, this collapses the 6-feature dimension (543 stock columns instead of 6*543). Additionally, `$vwap` is largely NaN in cn_data v1, breaking rectangular pivots.

**Implication:** Vendor train/eval scripts cannot run on cn_data v1 without a loader patch or building cn_data_rolling.

### Blocker 3: Paper test period unavailable

Even with cn_data_rolling, data must extend through 2024-12-31 for the published IC/SR.

### Partial smoke test (EvoAlpha adapter)

Ran metric pipeline on shifted splits via `scripts/alphasage_repro.py` (does not modify vendor code):

- Test: 2018-01-02 .. 2020-09-25 (667 days, 655 stocks)
- Target: 20-day forward return
- Factors: hand-crafted baselines (NOT AlphaSAGE GFN output)

| Baseline | IC | ICIR | RIC | RICIR | Ret SR |
|----------|-----|------|-----|-------|--------|
| neg_mom5 | -0.00005 | -0.0004 | 0.018 | 0.124 | 1.77 |
| neg_mom20 | 0.013 | 0.090 | 0.040 | 0.266 | 2.64 |
| vol_zscore20 | -0.001 | -0.029 | -0.008 | -0.067 | 1.71 |
| low_vol20 | -0.007 | -0.045 | 0.019 | 0.105 | 0.48 |

These validate the **metric computation plumbing** only. They are not AlphaSAGE results and must not be compared to paper targets.

---

## What is possible now vs what requires extended data

| Task | cn_data v1 (to 2020-09) | cn_data_rolling + extended |
|------|-------------------------|----------------------------|
| Run vendor `train_gfn.py` | No (loader + data) | Yes |
| Run vendor `run_adaptive_combination.py` at paper splits | No (2021-2024 OOR) | Yes |
| Paper IC/SR gate | **No** | Yes |
| Partial shifted-split metric smoke test | Yes (via EvoAlpha adapter) | Yes |
| In-training test IC from GFN logs | Partial (2018-2020-09) | Full (2018-2020) |
| Compare EvoAlpha GFlowNet learner to AlphaSAGE | Blocked until baseline exists | Yes |

---

## Unblock checklist

1. ~~**Build cn_data_rolling** through at least 2024-12-31~~ **DONE** (542/542 stocks, calendar to 2026-07-10).
2. ~~**Point EvoAlpha config** at cn_data_rolling with paper splits~~ **DONE** (`configs/data_csi300.yaml`).
3. ~~**Run Stage 1** (~10k episodes, GNN encoder, seed 0) on **GPU**~~ **DONE** — pool weak (best IC 0.038).
4. ~~**Run Stage 2** with `--train_end_year 2020`, `--expressions_file` pointing to final pool JSON~~ **DONE**.
5. ~~**Compare** test IC and RET_SR to paper within +/-20%~~ **FAIL** — see Deviation analysis.
6. ~~**Rerun** with matched PDM deps + multi-seed screen before downstream comparisons~~ **PDM rerun DONE — FAIL** (regressed vs non-PDM; see E1 PDM rerun).

---

## Unblock attempt results (2026-07-11)

**Verdict: DATA BLOCKER RESOLVED** — cn_data_rolling complete (542/542); EvoAlpha adapter verified on paper splits. E1 next: Stage 1 GFN on GPU.

### Build summary

| Item | Value |
|------|-------|
| **Status** | **Complete** (542/542 stocks dumped to qlib) |
| **Data path** | `data/qlib_data/cn_data_rolling` |
| **Calendar range** | 1990-12-19 .. **2026-07-10** (8679 days) |
| **Paper test window** | 2022-01-01 .. 2024-12-31 — **covered** |
| **Stocks in qlib** | **542** |

### EvoAlpha adapter verification (2026-07-11)

```bash
cd evoalpha
PYTHONPATH=. .venv/bin/pytest tests/test_qlib_adapter.py::test_load_real_csi300_if_available -v
# PASSED (~5 min first load; cached thereafter)
```

`configs/data_csi300.yaml`: `provider_uri: data/qlib_data/cn_data_rolling`, `train_end: 2020-12-31`, `valid_end: 2021-12-31`, `end: 2024-12-31`.

| Split | Shape (T, N, F) | Date range |
|-------|-----------------|------------|
| Train | (3164, 690, 6) | 2008-01-02 .. 2020-12-31 |
| Valid | (243, 690, 6) | 2021-01-04 .. 2021-12-31 |
| Test | (726, 690, 6) | 2022-01-04 .. 2024-12-31 |

### Checklist progress

| Step | Status |
|------|--------|
| 1. Build cn_data_rolling through 2024-12-31 | **Done** |
| 2. EvoAlpha config + paper splits | **Done** |
| 3. Stage 1 GFN training (GPU) | **Done** (10k ep, seed 0; best train IC 0.038) |
| 4. Stage 2 adaptive combination | **Done** (pool_9999.json, train_end_year=2020) |
| 5. Paper metric comparison | **FAIL** (IC −37%, SR −50% vs paper) |

### E1 remote run (2026-07-11)

| Item | Value |
|------|-------|
| Host | `evoalpha-gpu` |
| Stage 1 log | `~/evoalpha/runs/e1_train_gfn.log` |
| Stage 2 log | `~/evoalpha/runs/e1_stage2.log` |
| Pool | `vendor/AlphaSAGE/data/gfn_logs/pool_50/gfn_gnn_csi300_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0/pool_9999.json` |
| Stage 1 args (from log) | `seed=0, pool_capacity=50, n_episodes=10000, encoder_type=gnn, mask_dropout_prob=1.0, ssl_weight=1.0, nov_weight=0.3, update_freq=64, log_freq=500` |
| Best single IC (train 2010–2016) | **0.0380** at episode 9999 (plateaued at 0.0331 for ep 499–9499) |
| Max per-factor test_ic (monitor 2018–2020) | **0.0438** |
| Test IC / SR (2022–2024) | **0.0498 / 0.8466** |
| Valid IC / SR (2021) | −0.0281 / −1.8185 |

Stage 2 initially failed on unpatched `/your_path/...` QLIB_PATH; restarted with patched path ~30s later (successful run used `/home/yyt/evoalpha/data/qlib_data/cn_data_rolling`).

### E1 PDM rerun (2026-07-11)

Priority-2 action from Deviation analysis: match vendor PDM stack (Python 3.11, torch 2.4.0+cu121 per `pyproject.toml`) and rerun Stage 1+2 seed 0.

| Item | Value |
|------|-------|
| Host | `evoalpha-gpu` |
| Env | PDM install from `vendor/AlphaSAGE/pyproject.toml` |
| Stage 1 log | `~/evoalpha/runs/e1_train_gfn_pdm.log` |
| Stage 2 log | `~/evoalpha/runs/e1_stage2_pdm.log` |
| Best single IC (train 2010–2016) | **0.0414** (vs 0.0380 non-PDM) |
| Test IC / RIC / SR (2022–2024) | **0.0254 / 0.0331 / 0.2534** |
| Valid IC / SR (2021) | −0.0206 / −1.5972 |

**Outcome:** Gate still **FAIL**. PDM-matched deps did **not** recover paper numbers and **regressed** vs the first non-PDM E1 run on all three headline metrics:

| Metric | Non-PDM E1 | PDM rerun | Δ (PDM − non-PDM) |
|--------|------------|-----------|-------------------|
| Test IC | 0.0498 | 0.0254 | −0.0244 |
| Test RIC | 0.0587 | 0.0331 | −0.0256 |
| Test SR | 0.8466 | 0.2534 | −0.5932 |

**Interpretation:** Dependency drift (torch 2.5.1 / Python 3.12) was **not** the primary cause of the E1 gap. The weak Stage 1 pool hypothesis remains most plausible; PDM numerics may have found a worse local optimum. Paper IC 0.079 / SR 1.71 remain unreproduced on our `cn_data_rolling` build.

Machine-readable record: `docs/alphasage_repro_results.json` → `pdm_run`.

### Prior partial build (2026-07-10, superseded)

Earlier run stopped at 364/542 stocks; resumed to completion on 2026-07-11.

---

## Deviations from paper (current attempt)

| Deviation | Impact |
|-----------|--------|
| Weak Stage 1 pool (best train IC 0.038) | **Primary** — ensemble cannot reach paper IC 0.079 |
| Single seed (0) vs unknown multi-seed reporting | Medium — E4 requires n_seeds + std |
| torch 2.5.1 + Python 3.12 vs vendor PDM torch 2.4.0 + Python 3.11 | Medium — numerics / scheduler behavior |
| cn_data_rolling baostock build (542 stocks) vs paper data source unknown | Medium — universe 237–418 stocks in StockData panels |
| Stage 2 `n_factors=20` (README) vs `eval.sh` uses 50 | Low — ablation candidate |

---

## Deviation analysis (E1, 2026-07-11)

Systematic comparison of E1 remote run vs AlphaSAGE paper protocol (README + `train_gfn.py` / `run_adaptive_combination.py` hard-coded splits). Remote log inspection via `ssh evoalpha-gpu`.

### Deviation checklist

| Dimension | Paper / README | E1 actual | Match? | Likely impact |
|-----------|----------------|-----------|--------|---------------|
| **Stage 1 episodes** | 10,000 | 10,000 | Yes | — |
| **Pool capacity** | 50 | 50 | Yes | — |
| **Encoder** | `gnn` (RGCN) | `gnn` | Yes | — |
| **SSL / Novelty weights** | 1.0 / 0.3, linear decay → 0 | Same | Yes | — |
| **mask_dropout_prob** | 1.0 | 1.0 | Yes | — |
| **entropy_coef / temperature** | 0.01 / 1.0 | Same | Yes | — |
| **update_freq / log_freq** | 64 / 500 | Same | Yes | — |
| **Train panel (Stage 1)** | 2010-01-01 .. 2016-12-31 | Same (hard-coded) | Yes | — |
| **Monitor test (Stage 1 log)** | 2018-01-01 .. 2020-12-31 | Same | Yes | — |
| **Target / label_days** | `Ref(close,-20)/close-1` | 20 days | Yes | — |
| **Stage 2 train_end_year** | 2020 | 2020 | Yes | — |
| **Stage 2 splits** | valid=2021, test=2022–2024 | Same | Yes | — |
| **Stage 2 combination** | adaptive, window=`inf`, thresholds 0.015/0.15 | Same defaults | Yes | — |
| **Stage 2 n_factors** | 20 (README); 50 (`eval.sh`) | 20 | Partial | Low–medium |
| **Seed** | 0 shown; paper may use best-of-multi-seed | Single seed 0 | Partial | Medium |
| **QLIB data** | `cn_data_rolling` (baostock) | 542/542 dump, calendar → 2026-07-10 | Yes (built) | Medium if adj/universe differs |
| **CSI300 universe (StockData)** | Unknown | train 418 / monitor 334 / test 237 stocks | Unknown | Medium |
| **PyTorch / Python** | 2.4.0+cu121, py≥3.11 (`pyproject.toml`) | 2.5.1+cu121, Python 3.12 | **No** | Medium |
| **Stage 1 pool quality** | Implied IC≈0.079 post-combine | best train IC **0.038**; max monitor test_ic **0.044** | **No** | **High** |
| **train_gfn.py defaults vs used** | README overrides defaults | All README flags used (not script defaults) | Yes | — |
| **QLIB_PATH patch** | Must replace `/your_path/...` | Stage 1 patched; Stage 2 failed once then patched | Ops only | None on final metrics |

**Script defaults NOT used (for reference):** `pool_capacity=10`, `n_episodes=1000`, `encoder_type=lstm`, `mask_dropout_prob=0.5`, `ssl_weight=0.5`, `nov_weight=0.5`, `update_freq=128`, `log_freq=1000`. E1 correctly used README values.

### Ranked likely causes (IC/SR gap)

1. **Weak Stage 1 GFN pool (most plausible).** `best_single_ic` plateaued at 0.0331 from episode 499 through 9499, finishing at 0.0380. No factor exceeded monitor `test_ic=0.044` on 2018–2020. Adaptive combination on a weak pool caps ensemble IC well below 0.079. Validation 2021 IC is also negative (−0.028), consistent with poor factor quality / regime mismatch.

2. **Dependency / runtime drift from vendor lockfile (plausible).** Remote env: torch 2.5.1, Python 3.12, gfn 1.2.1. Vendor `pyproject.toml` pins torch **2.4.0** for cp311. Training log shows PyTorch LR-scheduler warning (`lr_scheduler.step()` before `optimizer.step()`), which skips the first scheduled LR step and may slow early learning.

3. **Data / universe differences in `cn_data_rolling` build (plausible).** Our baostock dump has 542 instruments; `StockData` rectangular panels are smaller (237 stocks on 2022–2024 test). Paper does not document exact universe size or adjustment pipeline; differences in forward-adjustment, delistings, or `$vwap` construction could shift IC. Less likely to explain the full gap alone given Stage 1 train IC is already low.

4. **Single-seed variance (less plausible for this magnitude).** README shows seed 0; paper may aggregate multiple seeds. A −37% IC / −50% SR gap is larger than typical single-seed noise, but multi-seed screening is still required per E4.

5. **Stage 2 hyperparameter mismatch (least plausible).** `n_factors=20` matches README; `eval.sh` uses 50 but that is an internal eval script, not README. Combination logic otherwise matches. Stage 2 is not the bottleneck given upstream pool weakness.

### Recommended reruns (minimal changes first)

| Priority | Action | Cost | Rationale |
|----------|--------|------|-----------|
| **1** | **Stage 2 ablation on existing pool:** rerun with `--n_factors 50` (per `eval.sh`) | ~15 min GPU | Cheapest check; no retrain |
| **2** | ~~**Match vendor PDM stack**~~ | ~~2 h GPU~~ | **DONE 2026-07-11 — regressed vs non-PDM** |
| **3** | **Multi-seed screen:** Stage 1 seeds `{0,1,2,3}` × 2k episodes; pick best monitor IC; full 10k on winner | ~4–8 h GPU | E4 hygiene + find lucky seed |
| **4** | **Extended training:** 20k episodes, seed 0, matched deps | ~4 h GPU | Pool plateau suggests under-training or local optimum |
| **5** | **Fix LR scheduler order** in `train_gfn.py` (swap `optimizer.step` / `weight_scheduler.step`) + rerun 10k | ~2 h GPU | Addresses logged PyTorch warning |
| **6** | **Patch `run_e1_remote.sh`** to sed-replace QLIB_PATH in both `train_gfn.py` and `run_adaptive_combination.py` | Ops | Prevent Stage 2 false-start |

Do **not** treat EvoAlpha GFlowNet comparisons as decision-grade against **paper** numbers until a rerun clears the ±20% gate or baseline is explicitly recalibrated (see below).

---

## Recalibration options (E1 gate still FAIL)

Per `CLAUDE.md` critical path: if AlphaSAGE does not reproduce within tolerance, **stop comparison work and recalibrate** what "AlphaSAGE baseline" means. Three paths:

| Option | Action | When to choose |
|--------|--------|----------------|
| **A — Multi-seed screen (P3)** | Stage 1 seeds `{0,1,2,3}` × 2k episodes; pick best monitor IC; full 10k on winner | Still want to chase paper numbers; accepts ~4–8 h GPU |
| **B — Data audit** | Compare `cn_data_rolling` universe/adjustments vs paper; audit StockData panel sizes (237 test stocks vs 542 qlib instruments) | Suspect baostock build or `$vwap`/adj pipeline mismatch |
| **C — Proceed with internal baseline** | Run EvoAlpha matrix using **observed bare-GFN** (non-PDM E1: IC **0.0498**, SR **0.8466**) as the internal AlphaSAGE-comparable cell, **not** paper 0.079 / 1.71 | Unblock Agents C1/D now; shell-vs-bare comparisons remain valid at matched budget |

**Recommendation:** Option **C** unblocks the matrix experiment while Option **B** runs in parallel on CPU (no new GPU jobs required for C). Option **A** is only worth GPU time if paper reproduction remains a hard requirement for publication claims.

Document whichever path is chosen in this file before Agent D produces comparison figures.

---

## Files

| File | Purpose |
|------|---------|
| `docs/alphasage_repro.md` | This report |
| `docs/alphasage_repro_results.json` | Machine-readable probe output |
| `scripts/build_cn_data_rolling.py` | Baostock fetch wrapper (CSI300-only default; `--dump-only` resume) |
| `vendor/AlphaSAGE/` | Unmodified vendor clone |

Re-run probe:

```bash
cd evoalpha
PYTHONPATH=. python scripts/alphasage_repro.py
```

---

## Recommendation for downstream agents

- **Agent D (experiments):** Do **not** compare to AlphaSAGE **paper** numbers (0.079 / 1.71). Either wait for recalibration or use **non-PDM E1 bare-GFN** (IC 0.0498, SR 0.8466) as internal baseline for matrix cells.
- **Agent C1 (GFlowNet):** May proceed on EvoAlpha CSI300 panels; AlphaSAGE paper parity **unverified** (E1 FAIL; PDM rerun regressed).
- **Agent A (data):** **Done** on build; **next:** universe/adjustment audit (recalibration option B).
- **Agent E (guardrails):** PDM rerun complete — gate still FAIL. **Next decision:** user picks recalibration path A/B/C above; no further GPU jobs until chosen.
