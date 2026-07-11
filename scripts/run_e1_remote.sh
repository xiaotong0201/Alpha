#!/usr/bin/env bash
# Remote E1: venv setup + AlphaSAGE Stage 1 (train_gfn.py) on evoalpha-gpu.
set -euo pipefail

REMOTE="${REMOTE:-evoalpha-gpu}"
SMOKE_EPISODES="${SMOKE_EPISODES:-100}"
FULL_EPISODES="${FULL_EPISODES:-10000}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"

ssh "${REMOTE}" bash << REMOTE_EOF
set -euo pipefail
set -o pipefail
REMOTE_BASE="\${HOME}/evoalpha"
ASAGE="\${REMOTE_BASE}/vendor/AlphaSAGE"
QLIB_PATH="\${REMOTE_BASE}/data/qlib_data/cn_data_rolling"
export PYTHONPATH="\${ASAGE}/src:\${ASAGE}:\${PYTHONPATH:-}"

if [[ ! -d "\${QLIB_PATH}" ]]; then
  echo "ERROR: qlib data missing at \${QLIB_PATH}"
  exit 1
fi

patch_qlib_path() {
  local script="\$1"
  if grep -q '/your_path/data/qlib_data/cn_data_rolling' "\${script}"; then
    sed -i.bak "s|/your_path/data/qlib_data/cn_data_rolling|\${QLIB_PATH}|g" "\${script}"
  fi
}

TRAIN_GFN="\${ASAGE}/train_gfn.py"
STAGE2="\${ASAGE}/run_adaptive_combination.py"
patch_qlib_path "\${TRAIN_GFN}"
patch_qlib_path "\${STAGE2}"

mkdir -p "\${REMOTE_BASE}/runs"
LOG="\${REMOTE_BASE}/runs/e1_train_gfn.log"
PIDFILE="\${REMOTE_BASE}/runs/e1_train_gfn.pid"

if [[ ! -x "\${REMOTE_BASE}/.venv/bin/python" ]]; then
  echo "==> Creating venv at \${REMOTE_BASE}/.venv"
  python3 -m venv "\${REMOTE_BASE}/.venv"
fi
source "\${REMOTE_BASE}/.venv/bin/activate"
pip install -U pip wheel setuptools -q

echo "==> Installing PyTorch 2.5.1 (CUDA 12.1) + AlphaSAGE deps..."
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121 -q
pip install \
  "numpy>=2.3.2" "pyqlib>=0.9.6" "baostock>=0.8.9" \
  "torchgfn>=1.2.1" "torch-geometric>=2.6.1" \
  "gymnasium>=1.2.0" "stable-baselines3>=2.7.0" "sb3-contrib>=2.7.0" \
  "joblib==1.3.2" "tensorboard>=2.20.0" "seaborn>=0.13.2" \
  "xgboost>=3.0.5" "jinja2>=3.1.6" "pandera>=0.25.0" "tqdm" -q
# Re-pin torch if a dependency upgraded it
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121 -q

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"
python -c "from alphagen.rl.env.wrapper import action2token; print('alphagen import ok')"

ARGS=(
  --seed 0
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

SKIP_SMOKE=${SKIP_SMOKE}
SMOKE_ONLY=${SMOKE_ONLY}
SMOKE_EPISODES=${SMOKE_EPISODES}
FULL_EPISODES=${FULL_EPISODES}

run_train() {
  local n_ep="\$1"
  cd "\${ASAGE}"
  python train_gfn.py "\${ARGS[@]}" --n_episodes "\${n_ep}"
}

if [[ "\${SKIP_SMOKE}" != "1" && "\${SMOKE_ONLY}" != "1" ]]; then
  echo "==> Smoke run: \${SMOKE_EPISODES} episodes" | tee "\${LOG}"
  run_train "\${SMOKE_EPISODES}" 2>&1 | tee -a "\${LOG}"
  echo "==> Smoke finished at \$(date -Is)" | tee -a "\${LOG}"
fi

if [[ "\${SMOKE_ONLY}" == "1" ]]; then
  echo "==> SMOKE_ONLY=1" | tee "\${LOG}"
  run_train "\${SMOKE_EPISODES}" 2>&1 | tee -a "\${LOG}"
  exit 0
fi

echo "==> Launching full Stage 1: \${FULL_EPISODES} episodes (nohup)" | tee -a "\${LOG}"
cd "\${ASAGE}"
nohup python train_gfn.py "\${ARGS[@]}" --n_episodes "\${FULL_EPISODES}" >> "\${LOG}" 2>&1 &
echo \$! > "\${PIDFILE}"
echo "PID=\$(cat "\${PIDFILE}")"
sleep 5
tail -n 40 "\${LOG}" || true
REMOTE_EOF

echo "==> Remote E1 launched. Monitor: ssh ${REMOTE} 'tail -f ~/evoalpha/runs/e1_train_gfn.log'"
