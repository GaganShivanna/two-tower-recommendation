#!/usr/bin/env bash
# Start Redis for local recommendation caching (Docker).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required. Install Docker Desktop: https://www.docker.com/products/docker-desktop/"
  exit 1
fi

docker compose up redis -d
echo "Redis is starting on redis://localhost:6379"
echo "Check: docker compose ps"
echo "Then run: make serve   (or make serve-with-redis)"
