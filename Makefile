SHELL := /bin/sh
PYTHON ?= python
VIDEO ?= data/raw/pool.mp4

.PHONY: help install run check

help:
	@echo "Targets:"
	@echo "  install  pip install -r requirements.txt"
	@echo "  run      run the pipeline (VIDEO=path/to/video.mp4)"
	@echo "  check    byte-compile all sources"

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	PYTHONPATH=src $(PYTHON) src/main.py --video $(VIDEO)

check:
	$(PYTHON) -m compileall -q src
