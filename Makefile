SHELL := /bin/sh
PYTHON ?= python
VIDEO ?= data/raw/pool.mp4

.PHONY: help install install-dev run check test

help:
	@echo "Targets:"
	@echo "  install      pip install -r requirements.txt"
	@echo "  install-dev  also install test tools (pytest)"
	@echo "  run          run the pipeline (VIDEO=path/to/video.mp4)"
	@echo "  check        byte-compile all sources"
	@echo "  test         run unit tests"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps "easyocr>=1.7"

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

run:
	PYTHONPATH=src $(PYTHON) src/main.py --video $(VIDEO)

check:
	$(PYTHON) -m compileall -q src

test:
	$(PYTHON) -m pytest -q
