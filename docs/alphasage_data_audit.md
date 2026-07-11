# AlphaSAGE `cn_data_rolling` Data Audit (E1 Option B)

**Date:** 2026-07-12  
**Branch:** `guard`  
**Related:** [alphasage_repro.md](./alphasage_repro.md) (E1 gate report)

---

## Executive summary

| Item | Finding |
|------|---------|
| **Primary data defect** | First baostock build silently dropped **148/655** CSI300 ever-members (2010ù2020) during `basic_info` fetch; only 542/693 symbols were dumped |
| **Fix applied** | `scripts/repair_cn_data_rolling.py` re-fetched missing symbols on `evoalpha-gpu`; dump now **690** feature dirs |
| **StockData impact** | Train panel: **515 ? 663** stocks, active/day **230 ? 298**; monitor/test: **237 ? 300** stocks |
| **Author data release** | **None** ù README points to standard qlib `cn_data`; code hardcodes `cn_data_rolling` built via vendor `fetch_baostock_data.py` |
| **Community reproduction** | [GitHub #4](https://github.com/BerkinChen/AlphaSAGE/issues/4): independent users report IC **~0.05ù0.06** with the documented baostock pipeline (same as our pre-repair E1) |
| **E1 gate implication** | Repair closes a real coverage gap but is **unlikely alone** to bridge IC 0.05 ? paper 0.079; recalibrate baseline (Option C) remains valid |

---

## 1. Vendor data pipeline (authoritative)

### Source files

| File | Role |
|------|------|
| `vendor/AlphaSAGE/src/data_collection/fetch_baostock_data.py` | Baostock download + forward-adjust + CSV export + qlib dump |
| `vendor/AlphaSAGE/src/data_collection/qlib_dump_bin.py` | Binary feature dump (Microsoft qlib format) |
| `vendor/AlphaSAGE/src/alphagen_qlib/stock_data.py` | Runtime loader: 6 features via `QlibDataLoader` + `stack/unstack` |
| `vendor/AlphaSAGE/README.md` | Says download standard qlib `cn_data` only ù **does not document** `cn_data_rolling` |

### Documented community workflow ([Issue #4](https://github.com/BerkinChen/AlphaSAGE/issues/4))

```bash
python scripts/get_data.py qlib_data --target_dir ~/AlphaSAGE/data/qlib_data/cn_data --region cn
cd ~/AlphaSAGE/src/data_collection && python fetch_baostock_data.py
# Patch QLIB_PATH in train_gfn.py / run_adaptive_combination.py ? cn_data_rolling
```

No pre-built `cn_data_rolling` tarball or release artifact exists in the repo or issues.

### Vendor `DataManager` steps

1. **Universe:** qlib `instruments/all.txt` codes + `baostock.query_all_stock(today)` + index codes (`sh.000300`, etc.)
2. **Basic info:** `query_stock_basic` per symbol (parallel)
3. **Adjust factors:** `query_adjust_factor` from IPO?1y
4. **K-line download:** `query_history_k_data_plus` with `adjustflag="2"` (??? raw), then:
   - Join forward/back adjust factors
   - Forward-adjust all prices to `forward_adjust_date` (default: **today** in `__main__`)
   - `vwap = amount / volume`; volume scaled by adjust factor
5. **Dump:** CSV ? `DumpDataAll` ? `cn_data_rolling/features/*.bin`
6. **Constituents:** Copy `csi300.txt` etc. from base `cn_data`, extend membership end dates to today

### `StockData` feature contract

```python
FeatureType: OPEN, CLOSE, HIGH, LOW, VOLUME, VWAP  # 6 channels
```

Loader pivots QlibDataLoader output with `df.stack().unstack(level=1)` ù requires rectangular 6-feature panels.

---

## 2. EvoAlpha build pipeline

`scripts/build_cn_data_rolling.py` wraps vendor `DataManager` without modifying vendor code.

| Step | Vendor default | Our wrapper (default) | Delta |
|------|----------------|----------------------|-------|
| Universe | All A-shares (~5000+) | **CSI300-only** from `cn_data/instruments/csi300.txt` + indices (~694 codes) | Narrower fetch; sufficient for CSI300 experiments |
| Download resilience | Abort on failure | `ResilientDataManager` skips failed k_data after 3 retries | Masks per-symbol failures |
| `basic_info` cache | Optional | `--use-cached-basic-info` can **lock in incomplete fetches** | **Root cause of 148 missing symbols** |
| Base `cn_data` path | `data/qlib_data/cn_data` (relative) | `~/.qlib/qlib_data/cn_data` | Same membership file content (690 unique CSI300 codes) |
| Forward adjust date | Today | Today | Match |
| Dump | Full vendor `_dump_qlib_data` | Same | Match |

---

## 3. Probe results (2026-07-12)

### Qlib bundle comparison

| Source | Calendar | `csi300.txt` entries | Feature dirs | Notes |
|--------|----------|---------------------|--------------|-------|
| `cn_data` v1 (Microsoft) | 1999-11-10 .. **2020-09-25** | 820 lines / 690 codes | 3875 | Legacy; no 2021ù2024 test window |
| `cn_data_rolling` **pre-repair** | 1990-12-19 .. 2026-07-10 | 820 / 690 | **542** | Incomplete CSI300 coverage |
| `cn_data_rolling` **post-repair** (remote) | 1990-12-19 .. 2026-07-12 | 820 / 690 | **690** | Full CSI300 symbol bins |
| EvoAlpha adapter (`qlib_adapter.py`) | paper splits | fixed N=690 union | ù | Different semantics than `StockData` |

### `StockData` panel sizes (`instrument=csi300`)

| Split | Period | Pre-repair (remote) | Post-repair (remote) | Interpretation |
|-------|--------|---------------------|----------------------|----------------|
| Stage-1 train | 2010-01-01 .. 2020-12-31 | T=2674, **N=515**, active/day ?230 | T=2674, **N=663**, active/day ?**298** | Rolling index: only ~300 names active per day is **expected** |
| Stage-1 monitor | 2021-01-01 .. 2021-12-31 | T=243, **N=237** | T=243, **N=300** | Near-full daily coverage post-repair |
| Stage-2 test | 2022-01-01 .. 2024-12-31 | T=726, **N=237** | T=726, **N=300** | Same |

**Key insight:** Train-period `close` NaN fraction ~55% pre-repair was partly **rolling-membership sparsity** (normal) and partly **missing symbol bins** (fixable). Post-repair, active/day ?298 matches CSI300 size (~300).

### Missing-symbol root cause

| Check | Value |
|-------|-------|
| Codes in `a_shares_list.txt` | 693 |
| Rows in `basic_info.csv` (pre-repair) | **542** |
| In list but not in `basic_info` | **152** |
| CSI300 ever-members 2010ù2020 missing from dump | **148** |
| Examples | `SH600016`, `SH600011`, `SH600008` (in list, absent from basic_info) |

Parallel `query_stock_basic` dropped symbols silently on first build; `--use-cached-basic-info` on resume preserved the incomplete CSV.

---

## 4. Step-by-step diff table (vendor vs our build)

| Dimension | Vendor `fetch_baostock_data.py` | Our `build_cn_data_rolling.py` | Material for IC? |
|-----------|--------------------------------|-------------------------------|------------------|
| Price adjustment | Forward to `forward_adjust_date` via `foreAdjustFactor` | Same (inherits `DataManager`) | Low if date consistent |
| `vwap` | `amount / volume` post-adjust | Same | Low |
| Volume scaling | `/ foreAdjustFactor` | Same | Low |
| Feature set dumped | open, high, low, close, volume, vwap, factor | Same | ù |
| CSI300 membership file | Copied from base `cn_data`, end date ? today | Same via `_fix_constituents` | Medium (stale base ends 2020-09) |
| Universe breadth | All A-shares | CSI300-only default | Low for CSI300 |
| Symbol coverage | Depends on baostock success | **Was incomplete (542/690)** | **High (fixed)** |
| Calendar extension | Through latest baostock data | Same | Required for 2022ù2024 test |

---

## 5. External references

| Source | Relevance |
|--------|-----------|
| [AlphaSAGE README](https://github.com/BerkinChen/AlphaSAGE) | Standard qlib download only; no `cn_data_rolling` artifact |
| [Issue #4](https://github.com/BerkinChen/AlphaSAGE/issues/4) | Author workflow confirmed; IC ~0.05ù0.06 reported by users |
| [Issue #8](https://github.com/BerkinChen/AlphaSAGE/issues/8) | Weekend `query_all_stock` returns empty ù build on non-trading days fails |
| [chenditc/investment_data](https://github.com/chenditc/investment_data) | Extended qlib bins (alternative base); not used by AlphaSAGE vendor script |

**No author-hosted `cn_data_rolling` release** was found via repo, issues, or web search.

---

## 6. Fix applied (2026-07-12)

### Script

`scripts/repair_cn_data_rolling.py` ù identifies CSI300 ever-members missing from feature dump, re-fetches `basic_info` / adjust factors / k_data, re-dumps qlib bins.

```bash
# Remote (evoalpha-gpu)
cd ~/evoalpha
PYTHONPATH=vendor/AlphaSAGE/src .venv/bin/python scripts/repair_cn_data_rolling.py \
  --cn-data data/qlib_data/cn_data_rolling --max-workers 4
```

### Outcome

| Metric | Before | After |
|--------|--------|-------|
| Feature dirs | 542 | **690** |
| k_data pickles | 542 | **690** |
| Train `StockData` N | 515 | **663** |
| Train active stocks/day | ~230 | **~298** |
| Monitor/test N | 237 | **300** |

**Note:** Local Mac copy still has 542 dirs; sync from GPU required for local parity:

```bash
rsync -av evoalpha-gpu:~/evoalpha/data/qlib_data/cn_data_rolling/ data/qlib_data/cn_data_rolling/
```

---

## 7. Smoke test (post-repair)

Launched Stage-1 only, seed 2, 2000 episodes, paper-aligned dates (train 2010ù2020, monitor 2021):

```bash
SEEDS=2 EPISODES=2000 N_FACTORS_LIST=20 RUN_STAGE2=0 ./scripts/run_e1_paper_remote.sh
```

### Smoke outcome (2026-07-12, seed 2, 2000 ep)

| Metric | Post-repair 2k smoke | Pre-repair 10k ref (seed 2) |
|--------|---------------------|----------------------------|
| `best_single_ic` (checkpoints) | **0.0286** | 0.0440 |
| Global max monitor `test_ic` | **0.0411** | ~0.044 |
| StockData monitor N | **300** | 237 |

**Verdict:** Panel coverage improved materially, but monitor IC did **not** improve at 2k episodes. **Do not** launch full 10k x 5 E1 on data-fix alone.

See [alphasage_repro.md](./alphasage_repro.md#data-repair-smoke-2026-07-12).

---

## 8. Remaining unfixable / high-cost deltas

| Delta | Effort | Expected IC impact |
|-------|--------|-------------------|
| Forward-adjust anchor rolls with build date | Rebuild with pinned `--forward-adjust-date 2023-01-15` | Unknown; ablation optional |
| Base `cn_data` membership stale (ends 2020-09, extended artificially to 2026) | Rebuild from `chenditc/investment_data` latest release | Medium |
| Vendor Stage-1 dates (pre paper-patch) | Already patched in E1 launcher | Done |
| Full A-share universe vs CSI300-only | `--full` multi-day download | Low for CSI300 |
| Paper IC 0.079 vs community ~0.05 | Not explained by data alone | Suggests paper number may reflect undisclosed seed/search or non-public data tweaks |

---

## 9. Recommended next actions for E1

| Priority | Action | Rationale |
|----------|--------|-----------|
| **1** | **Accept repaired data as canonical** on `evoalpha-gpu`; rsync to local | Closes demonstrable 148-symbol gap |
| **2** | **Do not run full 10kù5 E1** unless 2k smoke shows material monitor-IC lift | GPU cost; community evidence suggests diminishing returns |
| **3** | **Recalibrate E1 gate to Option C** ù internal baseline IC ? 0.05, SR ? 0.85ù1.4 | Unblocks Agents C1/D; paper 0.079 not reproduced by author pipeline |
| **4** | Optional: pin `forward_adjust_date` + rebuild once | Low-cost ablation |
| **5** | Optional: open GitHub issue asking for pinned `cn_data_rolling` checksum / adjust date | Author has not responded on #4 IC gap |

### Obtain author-equivalent data (best available)

There is **no published author tarball**. Closest reproducible path:

1. Download qlib `cn_data` (Microsoft or chenditc extended bundle).
2. Run vendor `fetch_baostock_data.py` **on a trading day** (Issue #8).
3. Verify `len(features/) == 690` and train `StockData` active/day ? 298.
4. Use `repair_cn_data_rolling.py` if `basic_info` row count < `a_shares_list` line count.

---

## Files

| File | Purpose |
|------|---------|
| `docs/alphasage_data_audit.md` | This audit |
| `scripts/build_cn_data_rolling.py` | Initial baostock build wrapper |
| `scripts/repair_cn_data_rolling.py` | Gap repair (added 2026-07-12) |
| `vendor/AlphaSAGE/src/data_collection/fetch_baostock_data.py` | Vendor pipeline (read-only) |
