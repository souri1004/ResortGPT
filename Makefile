# ResortGPT - one-command rebuild. On Windows without `make`, use scripts/run.ps1.
PY ?= .venv/Scripts/python.exe

.PHONY: setup data generate clean forecast timemachine tokens concierge ui mlflow-ui test lint all

setup:
	py -3.11 -m venv .venv
	$(PY) -m pip install -e ".[dev,neural]"

data:            ## generate + clean + curate + report
	$(PY) -m resortgpt.data.pipeline all

generate:
	$(PY) -m resortgpt.data.pipeline generate

clean:
	$(PY) -m resortgpt.data.pipeline clean

forecast:        ## D1: backtest + 90-day forecast + allocation + report (+ MLflow)
	$(PY) -m resortgpt.forecast.pipeline

timemachine:     ## replay the system at past dates (feeds the Time Machine page)
	$(PY) -m resortgpt.forecast.timemachine

tokens:           ## D3: token health, fraud cases and member segments
	$(PY) -m resortgpt.tokens.pipeline

concierge:       ## D2: concierge member/resort data + search index
	$(PY) -m resortgpt.data.build_concierge_data
	$(PY) -m resortgpt.concierge.ingest.indexer

ui:              ## one app for every role (demo sign-in)
	$(PY) -m streamlit run src/resortgpt/ui/app.py

mlflow-ui:
	.venv/Scripts/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

all: data forecast timemachine tokens concierge test
