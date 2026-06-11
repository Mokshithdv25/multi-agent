.PHONY: demo trace-demo test install install-langchain

demo:
	PYTHONPATH=src python3 -m multi_agent_lab --request "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams" --context-file examples/product_launch.md

trace-demo:
	PYTHONPATH=src python3 -m multi_agent_lab --request "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams" --context-file examples/product_launch.md --trace-dir runs

test:
	PYTHONPATH=src pytest

install:
	python3 -m pip install -e ".[dev]"

install-langchain:
	python3 -m pip install -e ".[dev,langchain]"
