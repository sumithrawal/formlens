#!/usr/bin/env bash
# Pull-based deploy on the box: fetch the newest image from ghcr.io, restart, migrate, check health.
#   scripts/deploy.sh                 # deploy :latest
#   FORMLENS_TAG=<sha> scripts/deploy.sh   # deploy (or roll back to) one exact commit
# Needs a one-time `docker login ghcr.io` (the package is private; see docs/ci-cd.md).
set -euo pipefail
cd "$(dirname "$0")/.."

export FORMLENS_TAG="${FORMLENS_TAG:-latest}"
compose=(docker compose --profile deploy)

echo "== pull ghcr.io/sumithrawal/formlens:${FORMLENS_TAG}"
"${compose[@]}" pull api

echo "== start db + api"
"${compose[@]}" up -d

echo "== migrations (from the image just pulled)"
"${compose[@]}" run --rm --no-deps api python -m scripts.migrate

echo "== health check"
for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null; then
    echo "healthy: $(curl -fsS http://127.0.0.1:8000/health)"
    exit 0
  fi
  sleep 2
done
echo "UNHEALTHY after 60 s; recent logs:" >&2
"${compose[@]}" logs --tail 50 api >&2
exit 1
