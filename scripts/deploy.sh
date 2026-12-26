#!/usr/bin/env bash
# Pull-based deploy on the box: fetch the newest image from ghcr.io, restart, migrate, check health.
#   scripts/deploy.sh                 # deploy :latest
#   BATCHWATCH_TAG=<sha> scripts/deploy.sh # deploy (or roll back to) one exact commit (FORMLENS_TAG still works)
#   BATCHWATCH_SKIP_PULL=1 BATCHWATCH_TAG=<local tag> scripts/deploy.sh   # an image built on this box (pre-merge check)
# No login needed: ghcr.io/sumithrawal/batchwatch is public (a stale saved login makes ghcr answer "denied"; see docs/ci-cd.md).
set -euo pipefail
cd "$(dirname "$0")/.."

export BATCHWATCH_TAG="${BATCHWATCH_TAG:-${FORMLENS_TAG:-latest}}"
compose=(docker compose --profile deploy)

if [ "${BATCHWATCH_SKIP_PULL:-0}" = "1" ]; then
  echo "== skip pull: using the local image ghcr.io/sumithrawal/batchwatch:${BATCHWATCH_TAG}"
else
  echo "== pull ghcr.io/sumithrawal/batchwatch:${BATCHWATCH_TAG}"
  "${compose[@]}" pull api
fi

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
