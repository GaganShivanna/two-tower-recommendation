#!/usr/bin/env bash
# One-command local setup: install deps, train, start API.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
# Required on macOS when PyTorch and FAISS are both installed
export KMP_DUPLICATE_LIB_OK=TRUE

if [[ ! -d .venv ]]; then
  echo "==> Creating virtual environment"
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

echo "==> Installing dependencies (first run may take a few minutes)"
pip install -q -e ".[dev]"

if [[ "${USE_MOVIELENS:-1}" == "1" ]]; then
  echo "==> Preparing MovieLens dataset (real movie ratings)"
  python scripts/prepare_movielens.py --output data/processed --config configs/movielens.yaml
  TRAIN_CONFIG="configs/movielens.yaml"
else
  echo "==> Generating synthetic sample data"
  python scripts/generate_sample_data.py --output data/processed
  TRAIN_CONFIG="configs/default.yaml"
fi

echo "==> Training models (two-tower, FAISS index, reranker)"
python -m recsys.training.train --project-root "$ROOT" --config "$TRAIN_CONFIG"

echo ""
echo "==> Starting API on http://127.0.0.1:8001"
echo "    Open http://127.0.0.1:8001/docs in your browser for interactive API docs."
echo "    Press Ctrl+C to stop."
echo ""
python -m recsys.serving.app --project-root "$ROOT" --config "$TRAIN_CONFIG"
