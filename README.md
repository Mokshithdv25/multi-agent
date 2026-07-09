# Self-Healing DevOps Workflow

This project is a Python workflow that repairs a small broken deployment in a controlled sandbox.

The included demo starts from a failed GitHub Action alert and a runtime error log. The workflow reads the failure, inspects the affected service files, identifies the broken function call, applies a minimal patch to a copied repository, runs the test suite, and writes a simulated pull request artifact with the diagnosis and verification output.

The default run never edits the original demo service. It copies the service into `runs/` and applies the repair there unless `--in-place` is explicitly used.

## What It Does

- Reads a failed deployment alert from `.github/alerts/failed_action.json`.
- Reads the captured runtime error from `logs/runtime_error.log`.
- Inspects the relevant Python source and test files.
- Diagnoses a missing function call in the checkout service.
- Applies an exact-match patch through a sandboxed tool interface.
- Runs `pytest` against the repaired sandbox.
- Creates a simulated pull request file after the tests pass.
- Optionally exports a JSONL trace of the workflow, tool calls, and results.

## Demo Scenario

The fixture in `examples/broken_service` contains a checkout service with a deployment regression:

```text
AttributeError: module 'orders' has no attribute 'calculate_total'
```

`app.py` calls `orders.calculate_total`, but `orders.py` exposes `calculate_order_total`. The workflow finds that mismatch, patches the call site, runs the service tests, and records the repair.

## Workflow

```text
Failed deployment alert
        |
        v
Alert Listener -> Log Reader -> Repo Inspector -> Root Cause Analyzer
                                                  |
                                                  v
                                            Patch Author
                                                  |
                                                  v
                                            Local Tester
                                           /            \
                                  tests fail             tests pass
                                      |                      |
                                      v                      v
                                Patch Author            PR Author
                                                            |
                                                            v
                                                        Finalizer
```

The workflow can run as a LangGraph `StateGraph` when LangGraph is installed. Without LangGraph, it uses the local runner in this repository with the same node order and routing behavior.

## Tool Interface

Repository and deployment actions go through a small simulated MCP-style server. The workflow nodes call named tools instead of reading files, writing patches, or running tests directly:

```text
github.get_failed_action
deployment.read_runtime_log
repo.list_files
repo.read_file
sandbox.apply_patch
sandbox.run_tests
github.create_pull_request
```

This keeps the repair path auditable: each tool call, result, duration, and loop step can be written to a trace file.

## Quick Start

Install the development dependencies:

```bash
python3 -m pip install -e ".[dev]"
```

Run the included repair demo:

```bash
python3 -m multi_agent_lab
```

Run the demo and write a trace file:

```bash
python3 -m multi_agent_lab --trace-dir runs
```

Print the complete workflow state as JSON:

```bash
python3 -m multi_agent_lab --trace-dir runs --json
```

You can also use the installed console scripts:

```bash
multi-agent-lab --trace-dir runs
self-healing-devops --trace-dir runs
```

## Running Against Another Repository Copy

The current repair logic expects the same kind of deployment fixture used by the demo:

```text
.github/alerts/failed_action.json
logs/runtime_error.log
source files referenced by the runtime error
tests runnable with pytest
```

Run against another compatible repository copy:

```bash
python3 -m multi_agent_lab --repo /path/to/repo --trace-dir runs
```

By default, `--repo` is copied into a sandbox before patching. Use `--in-place` only when you intentionally want the workflow to modify the provided path.

## Trace Output

`--trace-dir runs` writes `runs/<run_id>.jsonl`.

Trace records include:

- `span`: node duration, input size, output size, status, and tool-call count.
- `agent_loop`: workflow step, iteration, and tools used.
- `tool_call`: tool name, arguments, agent name, and iteration.
- `tool_result`: tool output, success status, and latency.
- `event`: human-readable progress event.

## Key Files

The self-healing workflow is implemented through these files:

```text
src/multi_agent_lab/
  cli.py             Command-line entry point
  devops_graph.py    Self-healing workflow and LangGraph/local runner selection
  devops_agents.py   Workflow node implementations
  mcp_sim.py         Simulated MCP server and client
  observability.py   JSONL trace export and span helpers
  state.py           Shared workflow state types

examples/broken_service/
  app.py
  orders.py
  logs/runtime_error.log
  .github/alerts/failed_action.json
  tests/test_app.py

tests/
  test_devops_graph.py
  test_mcp_sim.py
```

## Verification

Run the test suite:

```bash
python3 -m pytest
```

The tests cover the repair loop, MCP tool calls, sandbox patching, local verification, simulated pull request creation, and JSONL trace export.
