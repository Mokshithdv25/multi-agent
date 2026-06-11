# Multi-Agent Lab

Multi-Agent Lab is a Python project that turns a rough product or business request into an executive-ready strategy brief through a small team of specialized agents.

It is designed to work in two modes:

- `heuristic`: deterministic local mode for demos, tests, and development without API keys.
- `langchain`: live LLM mode using LangChain chat models inside the same LangGraph workflow.

## Recruiter-Signal Features

This project is intentionally built around the agent engineering patterns recruiters ask about:

- Agent loop: every specialist runs a two-step loop: decide tool calls, collect observations, then synthesize.
- Tool calling: tools are registered centrally, called with structured records, and returned as typed observations.
- Multi-agent orchestration: LangGraph coordinates supervisor, planner, researcher, strategist, writer, critic, reviser, and finalizer nodes.
- Conditional routing: the critic score gates whether the graph routes to revision or final output.
- Observability: each run emits spans, loop events, tool-call records, and tool results to JSONL.
- Offline testability: deterministic heuristic mode makes CI reliable without API keys.

## Agent Workflow

```text
Supervisor -> Planner -> Researcher -> Strategist -> Writer -> Critic
                                                     ^          |
                                                     |          v
                                                 Reviser <- score gate
                                                     |
                                                     v
                                                  Finalizer
```

The workflow uses a quality gate. If the critic score is below the configured threshold, the reviser improves the draft and the critic checks it again until the score passes or the revision limit is reached.

Each active agent uses the shared `ToolCallingAgentRuntime`:

```text
iteration 1: select tools -> execute tools -> store observations
iteration 2: synthesize response from state + tool observations
```

Built-in tools:

- `extract_keywords`
- `segment_hypotheses`
- `integration_map`
- `risk_register`
- `metrics_plan`

## Quick Start

Run the deterministic offline demo:

```bash
.venv/bin/python -m multi_agent_lab \
  --request "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams" \
  --context-file examples/product_launch.md \
  --trace-dir runs
```

Install for local development:

```bash
python3 -m pip install -e ".[dev]"
pytest
```

Install LangChain and LangGraph integrations:

```bash
python3 -m pip install -e ".[dev,langchain]"
```

Run with a live LangChain model:

```bash
export OPENAI_API_KEY="..."
multi-agent-lab \
  --llm langchain \
  --model openai:gpt-4.1-mini \
  --request "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams" \
  --context-file examples/product_launch.md
```

The `--model` value is passed directly to LangChain's `init_chat_model`, so you can use any provider string supported by your installed LangChain integrations.

## Observability

Use `--trace-dir runs` to write a JSONL trace file per run:

```bash
.venv/bin/python -m multi_agent_lab \
  --request "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams" \
  --context-file examples/product_launch.md \
  --trace-dir runs \
  --json
```

Trace records include:

- `span`: node duration, input size, output size, status, and tool-call count.
- `agent_loop`: per-agent loop iteration and action.
- `tool_call`: structured tool call with agent, tool name, args, and iteration.
- `tool_result`: tool output, status, and latency.
- `event`: human-readable trace summary for the final report.

## What It Builds

Each run returns a markdown brief with:

- Goal and operating assumptions
- Research observations and unknowns
- Positioning and rollout strategy
- Risks and mitigations
- Next steps
- Critic score and agent trace
- Agent loop trace
- Tool call trace

## Project Layout

```text
src/multi_agent_lab/
  agents.py       Agent node implementations
  cli.py          Command-line interface
  graph.py        LangGraph workflow and local fallback runner
  llm.py          Heuristic and LangChain LLM adapters
  observability.py JSONL trace export and span helpers
  runtime.py      Tool-calling agent loop
  state.py        Shared workflow state types
  tools.py        Tool registry and built-in tools
tests/            Unit tests for the offline workflow
examples/         Example context files
docs/             Architecture notes
```

## Design Notes

- The business logic is independent of any single model provider.
- The graph compiles with LangGraph when installed and automatically falls back to an equivalent local runner when it is not.
- Tests use the deterministic heuristic adapter, so CI does not need network access or API keys.
- Observability is stored in plain JSONL so traces can be inspected, loaded into dashboards, or attached to portfolio demos.
