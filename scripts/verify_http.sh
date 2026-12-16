#!/usr/bin/env bash
# Isolated, one-shot local TCP smoke test; does not reuse a possibly occupied port.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports
for path in reports/http_live.json reports/http_live.json.receipt.json reports/uvicorn.log; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "Existing evidence protected: $path. Use a fresh experiment workspace." >&2
    exit 1
  fi
done
unset PHYSIML_MODEL_PATH PHYSIML_MODEL_SHA256
# Confirm the local run is complete before starting the server.
uv run --locked python -c 'from pathlib import Path; from physiml.artifacts import verify_experiment_files; from physiml.receipts import training_binding; root=Path.cwd(); training_binding(root, verify_experiment_files(root))'

# Reserve an ephemeral local port. uvicorn binds it immediately after this probe.
port="$(uv run python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
export PHYSIML_HTTP_PORT="$port"
uv run --locked uvicorn physiml.api:app --host 127.0.0.1 --port "$port" > reports/uvicorn.log 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT

ready=0
for ((i=0; i<80; i++)); do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "PhysiML HTTP server exited during startup (port $port):" >&2
    cat reports/uvicorn.log >&2
    exit 1
  fi
  if curl --noproxy '*' --silent --fail --max-time 1 \
      "http://127.0.0.1:${port}/ready" > /dev/null; then
    ready=1
    break
  fi
  sleep 0.25
done
if [[ "$ready" != 1 ]]; then
  echo "PhysiML HTTP server did not become ready (port $port):" >&2
  cat reports/uvicorn.log >&2
  exit 1
fi

if ! uv run --locked python scripts/live_http_smoke.py; then
  echo "Live HTTP verification failed. Server log:" >&2
  cat reports/uvicorn.log >&2
  exit 1
fi
