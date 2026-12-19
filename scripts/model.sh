#!/usr/bin/env bash
set -euo pipefail
key="$PWD/data/inference.key"
cd "${BONSAI_DEMO_DIR:-$HOME/Desktop/Bonsai-demo}"
export BONSAI_GGUF="${BONSAI_GGUF:-$PWD/models/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PTQ1_0.gguf}"
export PORT=8189 BONSAI_CTX=8192 BONSAI_NGL=999 BONSAI_HOST=127.0.0.1
exec ./scripts/start_llama_server.sh -np 1 -b 256 -ub 128 --reasoning-budget 0 --alias bonsai --api-key-file "$key"
