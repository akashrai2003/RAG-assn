#!/usr/bin/env bash
set -euo pipefail
bin="${BONSAI_DEMO_DIR:-$HOME/Desktop/Bonsai-demo}/bin/cuda"
# Keep the full input window. Smaller CUDA microbatches leave room for Bonsai.
layers=0
microbatch=2048
context=4096
free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || true)
if [[ ${PL_EMBED_DEVICE:-auto} != cpu && $free =~ ^[0-9]+$ ]] && (( free >= 1250 )); then
  layers=999
  if (( free < 1450 )); then context=2048; fi
  microbatch=128
else
  export CUDA_VISIBLE_DEVICES=""
fi
echo "Embedding GPU layers requested: $layers, microbatch: $microbatch"
export LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}"
exec "$bin/llama-server" -m data/embedding.gguf --embedding --pooling last --alias qwen3 \
  -ngl "$layers" -t 6 -tb 8 -np 1 -c "$context" -b 2048 -ub "$microbatch" --host 127.0.0.1 --port 8190 --api-key-file data/inference.key "$@"
