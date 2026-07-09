from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping

from multi_agent_lab.agents import merge_state
from multi_agent_lab.mcp_sim import SimulatedMCPClient, create_mcp_client
from multi_agent_lab.observability import measure_span
from multi_agent_lab.state import AgentEvent, ToolCallRecord, ToolResultRecord, WorkflowState


def _event(agent: str, summary: str) -> list[AgentEvent]:
    return [{"agent": agent, "summary": summary}]


def _summary(text: str, *, limit: int = 140) -> str:
    normalized = " ".join(text.split())
    return normalized if len(normalized) <= limit else normalized[: limit - 3] + "..."


@dataclass
class MCPRunResult:
    content: str
    tool_call: ToolCallRecord
    tool_result: ToolResultRecord


@dataclass
class SelfHealingNodes:
    max_repair_attempts: int = 2

    def _client(self, state: WorkflowState) -> SimulatedMCPClient:
        return create_mcp_client(str(state["repo_path"]))

    def _call_mcp(
        self,
        state: WorkflowState,
        *,
        agent: str,
        name: str,
        args: Mapping[str, Any] | None = None,
        iteration: int = 1,
    ) -> MCPRunResult:
        args = dict(args or {})
        sequence = int(getattr(self, "_call_sequence", 0)) + 1
        setattr(self, "_call_sequence", sequence)
        call_id = f"{agent}-{iteration}-{sequence}-{name}"
        started = time.perf_counter()
        result = self._client(state).call_tool(name, args)
        duration_ms = float(result.get("duration_ms", round((time.perf_counter() - started) * 1000, 3)))
        content = _result_to_text(result)
        return MCPRunResult(
            content=content,
            tool_call={
                "id": call_id,
                "agent": agent,
                "name": f"mcp.{name}",
                "args": dict(args),
                "iteration": iteration,
            },
            tool_result={
                "id": call_id,
                "agent": agent,
                "name": f"mcp.{name}",
                "ok": bool(result.get("ok", True)),
                "output": content,
                "duration_ms": duration_ms,
            },
        )

    def _wrap_node(
        self,
        state: WorkflowState,
        *,
        node: str,
        agent: str,
        update: WorkflowState,
        started: float,
    ) -> WorkflowState:
        update["spans"] = [
            measure_span(
                run_id=str(state.get("run_id", "local")),
                node=node,
                agent=agent,
                started=started,
                state=state,
                output=update,
            )
        ]
        return update

    def alert_listener(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        result = self._call_mcp(state, agent="alert_listener", name="github.get_failed_action")
        payload = json.loads(result.content)
        alert_content = str(payload.get("content", result.content))
        alert = json.loads(alert_content)
        summary = f"{alert['workflow']} failed on {alert['branch']} at {alert['commit']}"
        update: WorkflowState = {
            "alert": alert_content,
            "events": _event("alert_listener", summary),
            "tool_calls": [result.tool_call],
            "tool_results": [result.tool_result],
            "loop_traces": [_loop(state, "alert_listener", "read_failed_action", [result.tool_call["name"]])],
        }
        return self._wrap_node(state, node="alert_listener", agent="alert_listener", update=update, started=started)

    def log_reader(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        result = self._call_mcp(state, agent="log_reader", name="deployment.read_runtime_log")
        payload = json.loads(result.content)
        log_content = str(payload.get("content", result.content))
        update: WorkflowState = {
            "error_log": log_content,
            "events": _event("log_reader", _summary(log_content)),
            "tool_calls": [result.tool_call],
            "tool_results": [result.tool_result],
            "loop_traces": [_loop(state, "log_reader", "read_runtime_error_log", [result.tool_call["name"]])],
        }
        return self._wrap_node(state, node="log_reader", agent="log_reader", update=update, started=started)

    def repo_inspector(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        list_result = self._call_mcp(state, agent="repo_inspector", name="repo.list_files")
        file_names = json.loads(list_result.content)["files"]
        selected = _select_relevant_files(file_names, state.get("error_log", ""))
        inspected: dict[str, str] = {}
        calls = [list_result.tool_call]
        results = [list_result.tool_result]
        for path in selected:
            read_result = self._call_mcp(
                state,
                agent="repo_inspector",
                name="repo.read_file",
                args={"path": path},
                iteration=1,
            )
            payload = json.loads(read_result.content)
            inspected[path] = str(payload["content"])
            calls.append(read_result.tool_call)
            results.append(read_result.tool_result)
        update: WorkflowState = {
            "inspected_files": inspected,
            "events": _event("repo_inspector", f"inspected {', '.join(inspected)}"),
            "tool_calls": calls,
            "tool_results": results,
            "loop_traces": [_loop(state, "repo_inspector", "inspect_repository", [call["name"] for call in calls])],
        }
        return self._wrap_node(state, node="repo_inspector", agent="repo_inspector", update=update, started=started)

    def root_cause_analyzer(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        diagnosis = diagnose_failure(state.get("error_log", ""), state.get("inspected_files", {}))
        update: WorkflowState = {
            "diagnosis": diagnosis,
            "events": _event("root_cause_analyzer", _summary(diagnosis)),
            "loop_traces": [_loop(state, "root_cause_analyzer", "diagnose_failure", [])],
        }
        return self._wrap_node(
            state,
            node="root_cause_analyzer",
            agent="root_cause_analyzer",
            update=update,
            started=started,
        )

    def patch_author(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        attempt = int(state.get("repair_attempts", 0) or 0) + 1
        patch = plan_patch(state.get("error_log", ""), state.get("inspected_files", {}))
        result = self._call_mcp(
            state,
            agent="patch_author",
            name="sandbox.apply_patch",
            args=patch,
            iteration=attempt,
        )
        patch_result = json.loads(result.content)
        diff = str(patch_result.get("diff", ""))
        update: WorkflowState = {
            "repair_attempts": attempt,
            "patch_plan": json.dumps(patch, indent=2),
            "patch_diff": diff or str(patch_result.get("message", "")),
            "events": _event("patch_author", _summary(diff or str(patch_result.get("message", "")))),
            "tool_calls": [result.tool_call],
            "tool_results": [result.tool_result],
            "loop_traces": [
                _loop(
                    state,
                    "patch_author",
                    f"apply_patch_attempt_{attempt}",
                    [result.tool_call["name"]],
                    iteration=attempt,
                )
            ],
        }
        return self._wrap_node(state, node="patch_author", agent="patch_author", update=update, started=started)

    def local_tester(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        result = self._call_mcp(
            state,
            agent="local_tester",
            name="sandbox.run_tests",
            args={"command": [__import__("sys").executable, "-m", "pytest", "-q"]},
            iteration=int(state.get("repair_attempts", 1) or 1),
        )
        payload = json.loads(result.content)
        ok = bool(payload.get("ok"))
        update: WorkflowState = {
            "test_status": "passed" if ok else "failed",
            "test_output": str(payload.get("output", "")),
            "healing_status": "verified" if ok else "repair_needed",
            "events": _event("local_tester", f"tests {'passed' if ok else 'failed'}"),
            "tool_calls": [result.tool_call],
            "tool_results": [result.tool_result],
            "loop_traces": [
                _loop(
                    state,
                    "local_tester",
                    "run_local_tests",
                    [result.tool_call["name"]],
                    iteration=int(state.get("repair_attempts", 1) or 1),
                )
            ],
        }
        return self._wrap_node(state, node="local_tester", agent="local_tester", update=update, started=started)

    def pr_author(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        body = "\n".join(
            [
                "## Summary",
                "- Fixed the deployment regression detected by the self-healing agent.",
                "- Applied a sandboxed patch through the MCP deployment bridge.",
                "",
                "## Diagnosis",
                state.get("diagnosis", ""),
                "",
                "## Patch",
                "```diff",
                state.get("patch_diff", ""),
                "```",
                "",
                "## Verification",
                f"- Local tests: {state.get('test_status', 'unknown')}",
                "```text",
                state.get("test_output", ""),
                "```",
            ]
        )
        result = self._call_mcp(
            state,
            agent="pr_author",
            name="github.create_pull_request",
            args={
                "title": "Fix self-healing deployment regression",
                "branch": f"agent/self-healing-{state.get('run_id', 'local')}",
                "body": body,
            },
        )
        payload = json.loads(result.content)
        update: WorkflowState = {
            "pr_url": str(payload["url"]),
            "pr_markdown": str(payload["markdown"]),
            "healing_status": "pull_request_opened",
            "events": _event("pr_author", f"opened simulated PR {payload['url']}"),
            "tool_calls": [result.tool_call],
            "tool_results": [result.tool_result],
            "loop_traces": [_loop(state, "pr_author", "open_pull_request", [result.tool_call["name"]], iteration=1)],
        }
        return self._wrap_node(state, node="pr_author", agent="pr_author", update=update, started=started)

    def finalizer(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        tool_trace = "\n".join(
            f"- {call['agent']} -> {call['name']} ({call['id']})"
            for call in state.get("tool_calls", [])
        )
        loop_trace = "\n".join(
            f"- {loop['agent']} iteration {loop['iteration']}: {loop['action']} "
            f"[{', '.join(loop['tool_calls']) or 'no tools'}]"
            for loop in state.get("loop_traces", [])
        )
        report = "\n\n".join(
            [
                "# Autonomous Self-Healing DevOps Agent Run",
                f"Run ID: {state.get('run_id', 'local')}",
                f"Repository sandbox: `{state.get('repo_path', '')}`",
                f"Status: `{state.get('healing_status', 'unknown')}`",
                f"Repair attempts: {state.get('repair_attempts', 0)}",
                f"Simulated PR: {state.get('pr_url', 'not opened')}",
                "## Diagnosis",
                state.get("diagnosis", ""),
                "## Patch Diff",
                "```diff\n" + state.get("patch_diff", "") + "\n```",
                "## Test Output",
                "```text\n" + state.get("test_output", "") + "\n```",
                "## Agent Loop Trace",
                loop_trace,
                "## MCP Tool Trace",
                tool_trace,
            ]
        )
        update: WorkflowState = {
            "final_report": report,
            "events": _event("finalizer", "self-healing run assembled"),
        }
        return self._wrap_node(state, node="finalizer", agent="finalizer", update=update, started=started)

    def route_after_tests(self, state: WorkflowState) -> str:
        if state.get("test_status") == "passed":
            return "pr_author"
        if int(state.get("repair_attempts", 0) or 0) < int(state.get("max_repair_attempts", self.max_repair_attempts)):
            return "patch_author"
        return "finalizer"


def diagnose_failure(error_log: str, inspected_files: Mapping[str, str]) -> str:
    match = re.search(r"AttributeError: module '([^']+)' has no attribute '([^']+)'", error_log)
    if match:
        module, missing_attr = match.groups()
        candidates = _function_names(inspected_files.get(f"{module}.py", ""))
        closest = _closest_name(missing_attr, candidates)
        return (
            f"The deployment failed because `{module}.{missing_attr}` is called but `{module}.py` "
            f"does not define that symbol. Closest available function: `{closest}`."
        )
    return "The failure appears to be a runtime regression. The agent will patch the smallest matching code path."


def plan_patch(error_log: str, inspected_files: Mapping[str, str]) -> dict[str, str]:
    match = re.search(r"AttributeError: module '([^']+)' has no attribute '([^']+)'", error_log)
    if not match:
        return {"path": "app.py", "find": "raise NotImplementedError", "replace": "return None"}

    module, missing_attr = match.groups()
    target_name = _closest_name(missing_attr, _function_names(inspected_files.get(f"{module}.py", "")))
    needle = f"{module}.{missing_attr}"
    replacement = f"{module}.{target_name}"
    for path, content in inspected_files.items():
        if needle in content:
            return {"path": path, "find": needle, "replace": replacement}
    return {"path": "app.py", "find": needle, "replace": replacement}


def _select_relevant_files(files: list[str], error_log: str) -> list[str]:
    selected = []
    modules = set(re.findall(r"module '([^']+)'", error_log))
    for path in files:
        if path in {"app.py", "tests/test_app.py"} or any(path == f"{module}.py" for module in modules):
            selected.append(path)
    return selected or [path for path in files if path.endswith(".py")][:4]


def _function_names(source: str) -> list[str]:
    return re.findall(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", source, flags=re.MULTILINE)


def _closest_name(target: str, candidates: list[str]) -> str:
    if not candidates:
        return target
    return max(candidates, key=lambda candidate: _token_overlap(target, candidate))


def _token_overlap(left: str, right: str) -> int:
    left_tokens = set(left.split("_"))
    right_tokens = set(right.split("_"))
    return len(left_tokens & right_tokens)


def _loop(
    state: WorkflowState,
    agent: str,
    action: str,
    tool_calls: list[str],
    *,
    iteration: int | None = None,
) -> dict[str, object]:
    return {
        "run_id": str(state.get("run_id", "local")),
        "agent": agent,
        "iteration": iteration if iteration is not None else 1,
        "action": action,
        "tool_calls": tool_calls,
        "observation_count": len(tool_calls),
    }


def _result_to_text(result: Mapping[str, Any]) -> str:
    clean = {key: value for key, value in result.items() if key != "duration_ms"}
    if set(clean) == {"content"}:
        return str(clean["content"])
    return json.dumps(clean, indent=2, default=str)


def run_local_node_sequence(nodes: SelfHealingNodes, state: Mapping[str, Any]) -> WorkflowState:
    current: WorkflowState = dict(state)
    for node in [
        nodes.alert_listener,
        nodes.log_reader,
        nodes.repo_inspector,
        nodes.root_cause_analyzer,
        nodes.patch_author,
        nodes.local_tester,
    ]:
        current = merge_state(current, node(current))
    while nodes.route_after_tests(current) == "patch_author":
        current = merge_state(current, nodes.patch_author(current))
        current = merge_state(current, nodes.local_tester(current))
    if nodes.route_after_tests(current) == "pr_author":
        current = merge_state(current, nodes.pr_author(current))
    current = merge_state(current, nodes.finalizer(current))
    return current
