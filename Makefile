export PYTHONPATH := src
PY := .venv/bin/python

.PHONY: setup build run test lint evaluate answers score
setup:
	uv sync --locked
	npm --prefix frontend ci
	$(MAKE) build
	bash scripts/fetch.sh

build:
	npm --prefix frontend run build

run:
	bash scripts/start.sh

test:
	$(PY) -m pytest -q
	npm --prefix frontend test

lint:
	.venv/bin/ruff check src tests evaluations
	.venv/bin/ruff format --check src tests evaluations

evaluate:
	$(PY) evaluations/run.py
	$(PY) evaluations/run.py --dataset evaluations/holdout.jsonl
	$(MAKE) score

score:
	$(PY) evaluations/score.py

answers:
	$(PY) evaluations/run.py --answers

.PHONY: check-pdf
check-pdf:
	$(PY) -m pdf_qa.ingest
	$(PY) scripts/check_pdf.py
