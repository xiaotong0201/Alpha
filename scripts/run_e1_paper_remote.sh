#!/usr/bin/env bash
# Paper-aligned AlphaSAGE E1 reproduction on the remote GPU host.
#
# This launcher keeps vendor/AlphaSAGE unmodified locally. On the remote copy it
# patches only hard-coded runtime details needed to match the paper protocol:
# qlib provider path and Chinese-market Stage-1 dates.
set -euo pipefail

REMOTE="${REMOTE:-evoalpha-gpu}"
REMOTE_BASE="${REMOTE_BASE:-~/evoalpha}"

# Paper Table 3: CSI300 uses 10k episodes; CSI500/S&P500 use 20k.
EPISODES="${EPISODES:-10000}"
SEEDS="${SEEDS:-0 1 2 3 4}"
N_FACTORS_LIST="${N_FACTORS_LIST:-20 50}"
STAGE2_TRAIN_END_YEAR="${STAGE2_TRAIN_END_YEAR:-2020}"
SEEDS_ENV="${SEEDS// /,}"
N_FACTORS_ENV="${N_FACTORS_LIST// /,}"

# Paper Section 4.1 Chinese split.
TRAIN_START="${TRAIN_START:-2010-01-01}"
TRAIN_END="${TRAIN_END:-2020-12-31}"
MONITOR_START="${MONITOR_START:-2021-01-01}"
MONITOR_END="${MONITOR_END:-2021-12-31}"

CUDA="${CUDA:-0}"
RUN_STAGE1="${RUN_STAGE1:-1}"
RUN_STAGE2="${RUN_STAGE2:-1}"
BACKGROUND="${BACKGROUND:-1}"

ssh "${REMOTE}" env \
  REMOTE_BASE="${REMOTE_BASE}" \
  EPISODES="${EPISODES}" \
  SEEDS="${SEEDS_ENV}" \
  N_FACTORS_LIST="${N_FACTORS_ENV}" \
  TRAIN_START="${TRAIN_START}" \
  TRAIN_END="${TRAIN_END}" \
  MONITOR_START="${MONITOR_START}" \
  MONITOR_END="${MONITOR_END}" \
  STAGE2_TRAIN_END_YEAR="${STAGE2_TRAIN_END_YEAR}" \
  CUDA="${CUDA}" \
  RUN_STAGE1="${RUN_STAGE1}" \
  RUN_STAGE2="${RUN_STAGE2}" \
  BACKGROUND="${BACKGROUND}" \
  bash -s <<'REMOTE_EOF'
set -euo pipefail

REMOTE_BASE="${REMOTE_BASE/#\~/$HOME}"
SEEDS="${SEEDS//,/ }"
N_FACTORS_LIST="${N_FACTORS_LIST//,/ }"
ASAGE="${REMOTE_BASE}/vendor/AlphaSAGE"
QLIB_PATH="${REMOTE_BASE}/data/qlib_data/cn_data_rolling"
RUN_DIR="${REMOTE_BASE}/runs"
JOB="${RUN_DIR}/e1_paper_repro_job.sh"
SUPERVISOR_LOG="${RUN_DIR}/e1_paper_repro_supervisor.log"

mkdir -p "${RUN_DIR}"
if [[ ! -d "${ASAGE}" ]]; then
  echo "ERROR: AlphaSAGE vendor missing at ${ASAGE}" >&2
  exit 1
fi
if [[ ! -d "${QLIB_PATH}" ]]; then
  echo "ERROR: qlib data missing at ${QLIB_PATH}" >&2
  exit 1
fi

cat > "${JOB}" <<'JOB_EOF'
#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${REMOTE_BASE/#\~/$HOME}"
ASAGE="${REMOTE_BASE}/vendor/AlphaSAGE"
QLIB_PATH="${REMOTE_BASE}/data/qlib_data/cn_data_rolling"
RUN_DIR="${REMOTE_BASE}/runs"
export PYTHONPATH="${ASAGE}/src:${ASAGE}:${PYTHONPATH:-}"

patch_qlib_path() {
  local script="$1"
  if grep -q '/your_path/data/qlib_data/cn_data_rolling' "${script}"; then
    sed -i.bak "s|/your_path/data/qlib_data/cn_data_rolling|${QLIB_PATH}|g" "${script}"
  fi
}

patch_stage2_ic_abs() {
  COMBINE="${ASAGE}/run_adaptive_combination.py" \
  python3 - <<'PY'
from pathlib import Path
import os

path = Path(os.environ["COMBINE"])
text = path.read_text()
old = """    ic_s_mean = ic_s.mean().item()
    ic_s_std = ic_s.std().item() if ic_s.std().item() > 1e-6 else 1.0
    ric_s_mean = ric_s.mean().item()
    ric_s_std = ric_s.std().item() if ric_s.std().item() > 1e-6 else 1.0"""
new = """    ic_s_mean = abs(ic_s.mean().item())
    ic_s_std = ic_s.std().item() if ic_s.std().item() > 1e-6 else 1.0
    ric_s_mean = abs(ric_s.mean().item())
    ric_s_std = ric_s.std().item() if ric_s.std().item() > 1e-6 else 1.0"""
if old not in text:
    if "ic_s_mean = abs(ic_s.mean().item())" in text:
        print("stage2 IC abs patch already applied")
    else:
        raise SystemExit("stage2 IC abs patch target not found")
else:
    path.write_text(text.replace(old, new))
    print("applied stage2 IC/RIC abs reporting patch")
PY
}

probe_stockdata_panels() {
  QLIB_PATH="${QLIB_PATH}" "${PY[@]}" - <<'PY'
import os
import sys
sys.path.insert(0, "src")
from alphagen_qlib.stock_data import StockData

qlib = os.environ["QLIB_PATH"]
panels = [
    ("stage1_train", "2010-01-01", os.environ["TRAIN_END"]),
    ("stage1_monitor", os.environ["MONITOR_START"], os.environ["MONITOR_END"]),
    ("stage2_test", "2022-01-01", "2024-12-31"),
]
for name, start, end in panels:
    d = StockData("csi300", start, end, qlib_path=qlib, device="cpu")
    print(f"StockData {name}: n_days={d.n_days} n_stocks={d.n_stocks} shape={tuple(d.data.shape)}")
PY
}

patch_stage1_dates() {
  TRAIN_GFN="${ASAGE}/train_gfn.py" \
  TRAIN_START="${TRAIN_START}" \
  TRAIN_END="${TRAIN_END}" \
  MONITOR_START="${MONITOR_START}" \
  MONITOR_END="${MONITOR_END}" \
  python3 - <<'PY'
import os
from pathlib import Path

path = Path(os.environ["TRAIN_GFN"])
text = path.read_text()
old_train = (
    "data = StockData(instrument=args.instrument, start_time='2010-01-01', "
    "end_time='2016-12-31', qlib_path=QLIB_PATH)"
)
new_train = (
    "data = StockData(instrument=args.instrument, "
    f"start_time='{os.environ['TRAIN_START']}', "
    f"end_time='{os.environ['TRAIN_END']}', qlib_path=QLIB_PATH)"
)
old_monitor = (
    "data_test = StockData(instrument=args.instrument, start_time='2018-01-01', "
    "end_time='2020-12-31', qlib_path=QLIB_PATH)"
)
new_monitor = (
    "data_test = StockData(instrument=args.instrument, "
    f"start_time='{os.environ['MONITOR_START']}', "
    f"end_time='{os.environ['MONITOR_END']}', qlib_path=QLIB_PATH)"
)
text = text.replace(old_train, new_train).replace(old_monitor, new_monitor)
path.write_text(text)
PY
}

choose_python() {
  if [[ -x "${REMOTE_BASE}/.venv-pdm/bin/python" ]]; then
    PY=("${REMOTE_BASE}/.venv-pdm/bin/python")
    return
  fi
  if command -v pdm >/dev/null 2>&1; then
    cd "${ASAGE}"
    pdm install
    PY=(pdm run python)
    return
  fi

  python3 -m venv "${REMOTE_BASE}/.venv-pdm"
  # Match the vendor PDM stack as closely as possible without editing vendor.
  "${REMOTE_BASE}/.venv-pdm/bin/python" -m pip install -U pip wheel setuptools
  "${REMOTE_BASE}/.venv-pdm/bin/python" -m pip install \
    torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu121
  "${REMOTE_BASE}/.venv-pdm/bin/python" -m pip install \
    "numpy>=2.3.2" "pyqlib>=0.9.6" "baostock>=0.8.9" \
    "torchgfn>=1.2.1" "torch-geometric>=2.6.1" \
    "gymnasium>=1.2.0" "stable-baselines3>=2.7.0" "sb3-contrib>=2.7.0" \
    "joblib==1.3.2" "tensorboard>=2.20.0" "seaborn>=0.13.2" \
    "xgboost>=3.0.5" "jinja2>=3.1.6" "pandera>=0.25.0" "tqdm"
  PY=("${REMOTE_BASE}/.venv-pdm/bin/python")
}

patch_qlib_path "${ASAGE}/train_gfn.py"
patch_qlib_path "${ASAGE}/run_adaptive_combination.py"
patch_stage1_dates
patch_stage2_ic_abs
choose_python

cd "${ASAGE}"
"${PY[@]}" - <<'PY'
import torch
print("python/torch ready", torch.__version__, "cuda", torch.cuda.is_available())
PY
probe_stockdata_panels

ARGS=(
  --instrument csi300
  --pool_capacity 50
  --log_freq 500
  --update_freq 64
  --encoder_type gnn
  --entropy_coef 0.01
  --entropy_temperature 1.0
  --mask_dropout_prob 1.0
  --ssl_weight 1.0
  --nov_weight 0.3
  --weight_decay_type linear
  --final_weight_ratio 0.0
)

echo "==> Paper-aligned E1 started at $(date -Is)"
echo "    train=${TRAIN_START}..${TRAIN_END} monitor=${MONITOR_START}..${MONITOR_END}"
echo "    seeds=${SEEDS} episodes=${EPISODES} n_factors=${N_FACTORS_LIST} stage2_train_end_year=${STAGE2_TRAIN_END_YEAR}"

for seed in ${SEEDS}; do
  pool_dir="${ASAGE}/data/gfn_logs/pool_50/gfn_gnn_csi300_50_${seed}-0.01-1.0-1.0-1.0-0.3-linear-0.0"
  pool_file="${pool_dir}/pool_$((EPISODES - 1)).json"

  if [[ "${RUN_STAGE1}" == "1" ]]; then
    log="${RUN_DIR}/e1_paper_train_seed${seed}_${EPISODES}.log"
    echo "==> Stage 1 seed=${seed} episodes=${EPISODES} log=${log}"
    "${PY[@]}" train_gfn.py "${ARGS[@]}" --seed "${seed}" --n_episodes "${EPISODES}" 2>&1 | tee "${log}"
  else
    echo "==> Stage 1 skipped for seed=${seed}; expecting ${pool_file}"
  fi

  if [[ ! -f "${pool_file}" ]]; then
    echo "ERROR: missing pool file ${pool_file}" >&2
    exit 1
  fi

  if [[ "${RUN_STAGE2}" == "1" ]]; then
    for nf in ${N_FACTORS_LIST}; do
      log="${RUN_DIR}/e1_paper_stage2_seed${seed}_${EPISODES}_nf${nf}.log"
      echo "==> Stage 2 seed=${seed} n_factors=${nf} log=${log}"
      "${PY[@]}" run_adaptive_combination.py \
        --expressions_file "${pool_file}" \
        --instruments csi300 \
        --threshold_ric 0.015 \
        --threshold_ricir 0.15 \
        --chunk_size 400 \
        --window inf \
        --n_factors "${nf}" \
        --cuda "${CUDA}" \
        --train_end_year "${STAGE2_TRAIN_END_YEAR}" \
        --seed "${seed}" 2>&1 | tee "${log}"
    done
  fi
done

if [[ "${RUN_STAGE2}" == "1" ]]; then
  COLLECT="${REMOTE_BASE}/scripts/collect_e1_paper_results.py"
  if [[ -f "${COLLECT}" ]]; then
    "${PY[@]}" "${COLLECT}" \
      --runs-dir "${RUN_DIR}" \
      --episodes "${EPISODES}" \
      --protocol-note "round2: paper CSI300 10k default + stage2 |IC|/|RIC| patch" \
      | tee "${RUN_DIR}/e1_paper_collect_${EPISODES}.json"
  fi
fi

echo "==> Paper-aligned E1 finished at $(date -Is)"
JOB_EOF

chmod +x "${JOB}"

if [[ "${BACKGROUND}" == "1" ]]; then
  nohup env \
    REMOTE_BASE="${REMOTE_BASE}" \
    EPISODES="${EPISODES}" \
    SEEDS="${SEEDS}" \
    N_FACTORS_LIST="${N_FACTORS_LIST}" \
    TRAIN_START="${TRAIN_START}" \
    TRAIN_END="${TRAIN_END}" \
    MONITOR_START="${MONITOR_START}" \
    MONITOR_END="${MONITOR_END}" \
    STAGE2_TRAIN_END_YEAR="${STAGE2_TRAIN_END_YEAR}" \
    CUDA="${CUDA}" \
    RUN_STAGE1="${RUN_STAGE1}" \
    RUN_STAGE2="${RUN_STAGE2}" \
    "${JOB}" > "${SUPERVISOR_LOG}" 2>&1 &
  echo "==> Launched paper-aligned E1 in background"
  echo "PID=$!"
  echo "Log: ${SUPERVISOR_LOG}"
  echo "Monitor: ssh ${HOSTNAME} 'tail -f ${SUPERVISOR_LOG}'"
else
  env \
    REMOTE_BASE="${REMOTE_BASE}" \
    EPISODES="${EPISODES}" \
    SEEDS="${SEEDS}" \
    N_FACTORS_LIST="${N_FACTORS_LIST}" \
    TRAIN_START="${TRAIN_START}" \
    TRAIN_END="${TRAIN_END}" \
    MONITOR_START="${MONITOR_START}" \
    MONITOR_END="${MONITOR_END}" \
    STAGE2_TRAIN_END_YEAR="${STAGE2_TRAIN_END_YEAR}" \
    CUDA="${CUDA}" \
    RUN_STAGE1="${RUN_STAGE1}" \
    RUN_STAGE2="${RUN_STAGE2}" \
    "${JOB}"
fi
REMOTE_EOF
