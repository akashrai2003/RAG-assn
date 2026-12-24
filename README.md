# PDF Q&A Assignment

A local question-answering app for searchable academic PDFs. Upload papers, ask across the library or select a subset, and follow citations into the PDF viewer.

## Run

Use Linux with uv, Node.js 24, npm, make, curl, openssl and util-linux. The launcher expects a compatible llama-server build under `$BONSAI_DEMO_DIR/bin/cuda`, its `scripts/start_llama_server.sh` launcher and Bonsai 27B weights. These are external prerequisites.

```bash
export BONSAI_DEMO_DIR="$HOME/Desktop/Bonsai-demo"
export BONSAI_GGUF="$BONSAI_DEMO_DIR/models/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PTQ1_0.gguf"
make setup
make run
```

Open http://127.0.0.1:8765. Setup downloads Qwen3 Embedding 0.6B. The application starts with an empty library on a fresh installation. Add one or more searchable PDFs, up to 20 MiB, 120 pages and 600 passages each. Leave the filter clear to search all documents. Changing the selection clears the chat.

Uploaded files, manifests and Chroma indexes stay under `data/`. Set `PL_EMBED_DEVICE=cpu` to force CPU embeddings. The automatic GPU choice uses free memory at startup. Set `PL_MEMORY=1` to use ephemeral vectors. Files and manifests still persist.

## How it works

PyMuPDF extracts page-local text, section labels, caption candidates and normalized coordinates. Numeric rows are reconstructed when column positions repeat under recognizable headers. The parser keeps the source text for ambiguous layouts. Scans, image interpretation and reliable symbolic math transcription are outside scope.

BM25 and dense retrieval feed reciprocal rank fusion. A comparison can reserve evidence from multiple papers. Up to six passages go to the local generator. The server validates each completed line before sending word events. The browser paces display and opens the cited page. The latest four answered questions can help resolve follow-ups.

On turns with history, the same local model rewrites the latest question into a standalone search query before retrieval. For example, after “Explain Figure 2 in FlashAttention,” the follow-up “How does it work?” can become “How does Figure 2 in FlashAttention work?” The browser supplies earlier user questions. The original question still goes to the answer model, with the rewrite as context if it changed. Selected documents constrain retrieval, and only retrieved excerpts serve as evidence. The first turn skips the extra inference call. If the rewrite fails, search uses the original question.

For an interview walkthrough, trace `api.ask` → `conversation.resolve` → `Library.retrieve` / `Search.retrieve` → `answer.generate` → `guardrails.validate`. The model helps resolve what the user means. Python handles PDF structure, search scope, source IDs and citation checks. The rewrite adds latency and can misread ambiguous history. The citation and numeric checks catch some unsupported claims. Semantic support still needs separate evaluation.

This single-user demo has no authentication. Keep it on localhost. Prompt filters, source ID checks and numeric consistency checks reduce common errors. They cannot guarantee factual correctness or defeat every indirect instruction.

## Checks

- `make test` runs backend and UI tests. `make lint` checks Python.
- `make check-pdf PDF=/path/to/paper.pdf` checks extraction and page metadata.
- `.venv/bin/python scripts/smoke.py` checks the running app after a paper has been uploaded.
- `make evaluate PDF=/path/to/assignment.pdf` runs retrieval on the [assignment PDF](https://arxiv.org/pdf/2512.02556v1) with the local inference services running. The fixture questions live in `evaluations/`. Reports are generated locally.
- `make score` reports the fraction of answerable questions where all expected pages occur in the top five passages. A page match does not establish answer correctness. Use `make answers PDF=/path/to/assignment.pdf` for manual grading against rubrics.
