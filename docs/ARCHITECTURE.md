# Architecture

The Self-Healing DevOps Workflow uses stateful execution and safe tool boundaries to repair a deployment fixture in a sandbox.

## Runtime Flow

```text
CLI
  |
  v
Sandboxed repository copy
  |
  v
LangGraph StateGraph
  |
  v
Simulated MCP Client
  |
  v
Simulated MCP Server
  |
  v
GitHub alert, deployment logs, repository files, sandbox tests, PR artifact
```

## LangGraph Nodes

- `alert_listener`: reads the failed GitHub Action alert.
- `log_reader`: pulls the runtime error log from the simulated deployment.
- `repo_inspector`: lists repository files and reads relevant source/test files.
- `root_cause_analyzer`: diagnoses the likely broken symbol or code path.
- `patch_author`: writes a minimal exact-match patch through the sandbox MCP tool.
- `local_tester`: runs the local verification command.
- `pr_author`: opens a simulated pull request artifact only after tests pass.
- `finalizer`: assembles a human-readable report with loop and MCP traces.

The conditional edge after `local_tester` routes back to `patch_author` when tests fail and the repair budget is not exhausted.

## MCP Simulation

`src/multi_agent_lab/mcp_sim.py` implements a small JSON-RPC style Model Context Protocol simulation. The graph nodes do not read files, write patches, or run tests directly. They call named MCP tools:

- `github.get_failed_action`
- `deployment.read_runtime_log`
- `repo.list_files`
- `repo.read_file`
- `sandbox.apply_patch`
- `sandbox.run_tests`
- `github.create_pull_request`

This makes tool use auditable and keeps the simulator isolated from the workflow logic.

## Safety Model

The default CLI never patches the source fixture directly. It copies the target repo into:

```text
runs/self_healing_<run_id>/repo
```

Patch application uses an exact-match replacement tool. File access is path-checked so tools cannot escape the sandbox root.

## Observability

Every node emits a span with timing and payload sizes. MCP interactions emit `tool_call` and `tool_result` records. Agent loop decisions emit `agent_loop` records.

Trace files are written as JSONL:

```bash
PYTHONPATH=src python3 -m multi_agent_lab --trace-dir runs
```

This creates:

```text
runs/<run_id>.jsonl
```

The JSONL format is easy to inspect, load into dashboards, or archive with run evidence.
