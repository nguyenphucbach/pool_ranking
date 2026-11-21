SHELL := /bin/sh

.PHONY: help run compile

help:
	@echo "Targets:"
	@echo "  run      Run the pool pipeline (PYTHONPATH=src)"
	@echo "  compile  Syntax-check key modules"

run:
	@PYTHONPATH=src python src/main.py

compile:
	@PYTHONPATH=src python -m py_compile src/core/pipeline.py src/preprocessing/table_mapper.py src/detection/yolo_detector.py

