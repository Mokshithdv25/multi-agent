# Architecture

Multi-Agent Lab is structured to show the mechanics of a production-style agent system without hiding them behind a single black-box prompt.

## Runtime Flow

```text
CLI
  |
  v
LangGraph StateGraph
  |
  v
Supervisor
  |
  v
Planner -> Researcher -> Strategist -> Writer -> Critic
                                          |          |
                                          |          v
                                          |       Reviser
                                          |          |
                                          +----------+
                                                     |
                                                     v
                                                 Finalizer
```

## Agent Loop

Specialist agents run through `ToolCallingAgentRuntime`.

1. The runtime receives the graph state and the agent profile.
2. The profile determines which tools the agent can call.
3. The runtime records structured `tool_call` events.
4. The tool registry executes each tool and records `tool_result` events.
5. The LLM adapter receives state plus tool observations.
6. The runtime records an agent loop trace and a span.

This keeps the agent loop testable even when the LLM provider changes.

## Tool Calling

Tools live in `src/multi_agent_lab/tools.py`.

- `extract_keywords`: extracts high-signal terms from the request and context.
- `segment_hypotheses`: proposes initial customer segments and adoption hypotheses.
- `integration_map`: identifies systems, data boundaries, and trust controls.
- `risk_register`: returns risks, severity, and mitigations.
- `metrics_plan`: proposes activation, adoption, retention, and quality metrics.

The registry returns typed tool results with latency and success status. That makes tool calls visible in tests, final reports, and JSONL traces.

## Multi-Agent Orchestration

The graph is defined in `src/multi_agent_lab/graph.py`.

- `supervisor` makes the orchestration plan explicit.
- `planner`, `researcher`, `strategist`, and `writer` produce the main artifact.
- `critic` parses a score from its output.
- Conditional routing sends low-scoring drafts to `reviser`.
- `finalizer` assembles the report and runtime trace summary.

When LangGraph is installed, the project returns a compiled `CompiledStateGraph`. Without LangGraph, it falls back to a local runner with the same node order and quality gate.

## Observability

`src/multi_agent_lab/observability.py` emits JSONL records:

- `span`: per-node duration, input size, output size, status, and tool count.
- `agent_loop`: per-agent loop iteration and action.
- `tool_call`: tool name, agent name, args, and iteration.
- `tool_result`: output, status, and latency.
- `event`: human-readable trace event.

Run:

```bash
.venv/bin/python -m multi_agent_lab \
  --request "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams" \
  --context-file examples/product_launch.md \
  --trace-dir runs
```

The generated `runs/<run_id>.jsonl` file is ignored by git and can be attached to demos or inspected during interviews.
