#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
test -x .venv/bin/python || { uv venv --python 3.12; uv pip install -r requirements.txt; }
.venv/bin/python init_config.py
set -a
source .env
set +a
mkdir -p data
bonsai_dir="${BONSAI_DIR:-$HOME/Desktop/Learning/Claude/PrismML/Bonsai-demo}"
model="${MODEL_PATH:-$bonsai_dir/models/Bonsai-8B.gguf}"
server="${LLAMA_SERVER:-$bonsai_dir/bin/mac/llama-server}"
test -x "$server" || { echo "Set LLAMA_SERVER to the Bonsai-compatible llama-server executable."; exit 1; }
test -r "$model" || { echo "Set MODEL_PATH to a local GGUF."; exit 1; }
export MODEL_LABEL="$(basename "$model")"
if ! docker compose up -d; then echo "Langfuse is offline. Feedback will queue in SQLite."; fi
if lsof -nP -iTCP:8117 -sTCP:LISTEN >/dev/null; then
  echo "Port 8117 is in use. Stop the previous model server before relaunching."; exit 1
fi
"$server" --model "$model" --alias folio-local --host 127.0.0.1 --port 8117 -c 8192 -np 1 --reasoning-budget 0 --reasoning-format none >data/llama.log 2>&1 &
model_pid=$!
trap 'kill "$model_pid" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<120; attempt++)); do
  curl -fsS --noproxy '*' http://127.0.0.1:8117/health >/dev/null 2>&1 && break
  kill -0 "$model_pid" 2>/dev/null || { tail data/llama.log; exit 1; }
  sleep 1
done
curl -fsS --noproxy '*' http://127.0.0.1:8117/health >/dev/null
.venv/bin/python app.py
