# ResortGPT - one-command rebuild. On Windows without `make`, use scripts/run.ps1.
PY ?= .venv/Scripts/python.exe

.PHONY: setup data generate clean test lint all

setup:
	py -3.11 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

data:            ## generate + clean + curate + report
	$(PY) -m resortgpt.data.pipeline all

generate:
	$(PY) -m resortgpt.data.pipeline generate

clean:
	$(PY) -m resortgpt.data.pipeline clean

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

all: data test
