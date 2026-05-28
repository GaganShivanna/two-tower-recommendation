#!/usr/bin/env bash
# Weekly retrain + eval (cron: 0 3 * * 0 cd /path/to/project && bash scripts/retrain_cron.sh)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
export PYTHONPATH=src KMP_DUPLICATE_LIB_OK=TRUE
python scripts/prepare_movielens.py --output data/processed --config configs/movielens.yaml
python -m recsys.training.train --project-root . --config configs/movielens.yaml
python -m recsys.training.evaluate --project-root . --config configs/movielens.yaml --save
echo "Retrain complete at $(date)"
