.PHONY: demo trace-demo test install install-langchain

demo:
	PYTHONPATH=src python3 -m multi_agent_lab

trace-demo:
	PYTHONPATH=src python3 -m multi_agent_lab --trace-dir runs

test:
	PYTHONPATH=src pytest

install:
	python3 -m pip install -e ".[dev]"

install-langchain:
	python3 -m pip install -e ".[dev,langchain]"
