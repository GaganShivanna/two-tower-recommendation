#!/usr/bin/env bash
# End-to-end local pipeline: data -> train -> serve
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

echo "==> Generating sample data"
python scripts/generate_sample_data.py --output data/processed

echo "==> Training models and building FAISS index"
python -m recsys.training.train --project-root "$ROOT"

echo "==> Done. Start API with:"
echo "    PYTHONPATH=src python -m recsys.serving.app --project-root \"$ROOT\""
