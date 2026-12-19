#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
fetch() {
  local file="data/$1" hash="$2" url="$3"
  if [[ ! -f "$file" ]]; then
    curl --retry 3 -fSL "$url" -o "$file.part"
    echo "$hash  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
  fi
  echo "$hash  $file" | sha256sum -c -
}
fetch paper.pdf 2bec0671778769c159ec389412727d1f3d4889fe1c71564b61edaa24705bd17b https://arxiv.org/pdf/2512.02556v1
model=06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439
fetch embedding.gguf "$model" "https://registry.ollama.ai/v2/library/qwen3-embedding/blobs/sha256:$model"
