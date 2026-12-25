#!/usr/bin/env bash
# MLflow UI for this box, opened through code-server at https://<host>.sslip.io/proxy/5000/ (docs/mlflow.md).
# 127.0.0.1 only: port 5000 never faces the network; code-server's login guards the proxy.
# --allowed-hosts: code-server forwards the browser's Host header, which MLflow refuses (403) unless listed;
#   *.sslip.io survives the IP change after a reboot. No --static-prefix: /proxy/ strips the path and the
#   UI's asset links are relative.
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
exec .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port "${PORT:-5000}" \
    --allowed-hosts "*.sslip.io,localhost:*,127.0.0.1:*"
