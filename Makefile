PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
export PYTHONPATH := src

.PHONY: help venv test parity bench clean

help:
	@echo "make venv    create .venv and install dev deps"
	@echo "make test    unit tests"
	@echo "make parity  compare against the Rust reference golden files"
	@echo "make bench   stemming throughput"

venv:
	python3 -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -e '.[dev]'

test:
	$(PY) -m pytest -q

parity:
	$(PY) tests/parity.py $(wildcard tests/golden_*.tsv)

bench:
	$(PY) -m kazsearch bench tests/bench_words.txt

clean:
	rm -rf __pycache__ .pytest_cache src/*.egg-info
