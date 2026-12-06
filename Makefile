PY ?= python3
VENV = .venv
BIN = $(VENV)/bin

.PHONY: setup run test clean

$(BIN)/python:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

setup: $(BIN)/python

run: setup
	$(BIN)/python run.py

test: setup
	$(BIN)/python -m pytest -q

clean:
	rm -rf $(VENV) data __pycache__ */__pycache__ .pytest_cache
