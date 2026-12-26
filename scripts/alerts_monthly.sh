#!/usr/bin/env bash
# Monthly alert refresh, run by deploy/systemd/batchwatch-alerts.timer (docs/alerts.md).
# 1. fetch: CDSCO portal only (the PDFs stopped in June 2025; Maharashtra is opt-in below).
# 2. load: everything cached under data/alerts/raw/ (idempotent; a report per run).
# If Postgres is down the fetch still caches the files and the next run loads them.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY -m scripts.fetch_alerts --source cdsco_portal --refresh-months 3
if [[ "${BATCHWATCH_FETCH_MH:-0}" == "1" ]]; then
  $PY -m scripts.fetch_alerts --source mh_fda
fi
$PY -m scripts.migrate
$PY -m scripts.load_alerts
