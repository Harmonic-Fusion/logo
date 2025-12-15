PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

.PHONY: venv install run freeze clean

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

run: install
	$(PY) lissajous_harmonic_ui.py

freeze: install
	$(PIP) freeze --exclude-editable > requirements-freeze.txt

clean:
	rm -rf $(VENV)
