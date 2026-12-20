PY ?= .venv/bin/python

.PHONY: setup test results quick all

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e . --no-deps

test:
	$(PY) -m pytest

results:
	$(PY) scripts/run_all.py

quick:
	$(PY) scripts/run_all.py --quick

all: test results
