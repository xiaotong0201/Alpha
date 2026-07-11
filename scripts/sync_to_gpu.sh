#!/usr/bin/env bash
# Sync EvoAlpha project + qlib rolling data + AlphaSAGE vendor to remote GPU host.
set -euo pipefail

REMOTE="${REMOTE:-evoalpha-gpu}"
REMOTE_BASE="${REMOTE_BASE:-~/evoalpha}"
LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"

RSYNC_OPTS=(
  -avz --progress
  --exclude '.git/'
  --exclude '__pycache__/'
  --exclude '*.pyc'
  --exclude '.venv/'
  --exclude 'runs/'
  --exclude 'data_cache/'
  --exclude '.pytest_cache/'
  --exclude '.mypy_cache/'
  --exclude 'data/qlib_data/cn_data_rolling/'
  --exclude 'data/baostock_tmp/'
)

echo "==> Remote: ${REMOTE}  base: ${REMOTE_BASE}"
echo "==> Local root: ${LOCAL_ROOT}"

ssh "${REMOTE}" "mkdir -p ${REMOTE_BASE}/data/qlib_data ${REMOTE_BASE}/vendor ${REMOTE_BASE}/runs"

echo "==> Rsync EvoAlpha repo (excluding large caches and cn_data_rolling)..."
rsync "${RSYNC_OPTS[@]}" \
  "${LOCAL_ROOT}/" "${REMOTE}:${REMOTE_BASE}/"

echo "==> Rsync cn_data_rolling ~700MB..."
rsync -avz --progress \
  "${LOCAL_ROOT}/data/qlib_data/cn_data_rolling/" \
  "${REMOTE}:${REMOTE_BASE}/data/qlib_data/cn_data_rolling/"

echo "==> Rsync vendor/AlphaSAGE..."
rsync -avz --progress \
  --exclude '__pycache__/' --exclude '.venv/' --exclude 'data/gfn_logs/' \
  "${LOCAL_ROOT}/vendor/AlphaSAGE/" \
  "${REMOTE}:${REMOTE_BASE}/vendor/AlphaSAGE/"

echo "==> Sync complete."
ssh "${REMOTE}" "du -sh ${REMOTE_BASE} ${REMOTE_BASE}/data/qlib_data/cn_data_rolling ${REMOTE_BASE}/vendor/AlphaSAGE 2>/dev/null || true"
