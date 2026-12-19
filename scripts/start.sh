#!/usr/bin/env bash
# Own the child processes so Ctrl-C also releases GPU memory.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
umask 077
mkdir -p data
for port in 8189 8190 8765; do
  if curl --silent --max-time 1 "http://127.0.0.1:$port/" -o /dev/null; then
    echo "Port $port is already occupied. Is PDF Q&A Assignment running?" >&2
    exit 1
  fi
done
if [[ ! -s data/inference.key ]]; then openssl rand -hex 32 >data/inference.key; fi
bash scripts/fetch.sh
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
# Reserve generation memory before checking available embedding VRAM.
for port in 8189 8190; do
  if [[ $port == 8189 ]]; then
    setsid bash scripts/model.sh >data/generation.log 2>&1 &
  else
    setsid bash scripts/embedding.sh >data/embedding.log 2>&1 &
  fi
  pids+=($!)
  echo "Waiting for local inference on $port"
  curl -fs --retry 60 --retry-connrefused --retry-delay 1 "http://127.0.0.1:$port/health" -o /dev/null || {
    echo "Model startup failed. Check data/*.log" >&2
    exit 1
  }
done
.venv/bin/python -m pdf_qa.ingest
if [[ "${PL_MEMORY:-0}" != 1 ]]; then .venv/bin/python -m pdf_qa.retrieval; fi
setsid .venv/bin/uvicorn pdf_qa.api:app --host 127.0.0.1 --port 8765 --no-access-log & pids+=($!)
wait -n
