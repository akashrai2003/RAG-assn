# PDF Q&A Assignment

A local question-answering app for the [DeepSeek-V3.2 paper](https://arxiv.org/pdf/2512.02556v1). It combines BM25 and Chroma retrieval, streams cited answers, and opens the supporting page in the PDF viewer.

## Run locally

Use Linux with uv, Node.js 24, npm, make, curl, openssl, util-linux and poppler-utils. The app uses a compatible Bonsai llama-server build and Ternary Bonsai 2 27B GGUF weights.

```bash
export BONSAI_DEMO_DIR="$HOME/Desktop/Bonsai-demo"
export BONSAI_GGUF="$BONSAI_DEMO_DIR/models/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PTQ1_0.gguf"
make setup
make run
```

Open http://127.0.0.1:8765. Setup fetches the PDF and Qwen3 Embedding 0.6B. The first launch builds the persistent index.

## Checks

- `make test` runs backend and frontend tests.
- `make check-pdf` validates extraction and generates `data/review.html`.
- `make evaluate` measures retrieval with the local model services running.
- `make score` summarizes recorded retrieval results.
