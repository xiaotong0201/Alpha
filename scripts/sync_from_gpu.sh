#!/usr/bin/env bash
# Pull remote GPU run artifacts and gfn pool logs into local runs/e1_remote/.
set -euo pipefail

REMOTE="${REMOTE:-evoalpha-gpu}"
REMOTE_BASE="${REMOTE_BASE:-~/evoalpha}"
LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DEST="${LOCAL_ROOT}/runs/e1_remote"

RSYNC_OPTS=(
  -avz --progress
  --exclude '.venv-pdm/'
  --exclude 'cn_data_rolling/'
  --exclude 'data/qlib_data/cn_data_rolling/'
)

mkdir -p "${DEST}/gfn_logs"

echo "==> Remote: ${REMOTE}  base: ${REMOTE_BASE}"
echo "==> Local dest: ${DEST}"

echo "==> Rsync remote runs/ (logs, stage2 outputs)..."
rsync "${RSYNC_OPTS[@]}" \
  "${REMOTE}:${REMOTE_BASE}/runs/" "${DEST}/"

echo "==> Rsync gfn_logs/ (pool JSON)..."
rsync "${RSYNC_OPTS[@]}" \
  "${REMOTE}:${REMOTE_BASE}/vendor/AlphaSAGE/data/gfn_logs/" "${DEST}/gfn_logs/"

echo "==> Sync complete."
du -sh "${DEST}" "${DEST}/gfn_logs" 2>/dev/null || true
ls -la "${DEST}" | head -30
