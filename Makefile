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
	$(PY) evaluations/run.py --pdf "$(PDF)"
	$(PY) evaluations/run.py --pdf "$(PDF)" --dataset evaluations/holdout.jsonl
	$(MAKE) score

score:
	$(PY) evaluations/score.py

answers:
	$(PY) evaluations/run.py --pdf "$(PDF)" --answers

.PHONY: check-pdf
PDF ?= data/paper.pdf
check-pdf:
	$(PY) scripts/check_pdf.py "$(PDF)"
