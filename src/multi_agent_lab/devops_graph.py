from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from multi_agent_lab.agents import merge_state
from multi_agent_lab.devops_agents import SelfHealingNodes, run_local_node_sequence
from multi_agent_lab.observability import new_run_id
from multi_agent_lab.state import WorkflowState


@dataclass
class LocalSelfHealingWorkflow:
    nodes: SelfHealingNodes

    def invoke(self, initial_state: Mapping[str, Any]) -> WorkflowState:
        state = _initial_state(initial_state, self.nodes.max_repair_attempts)
        return run_local_node_sequence(self.nodes, state)


def build_self_healing_workflow(*, max_repair_attempts: int = 2) -> Any:
    nodes = SelfHealingNodes(max_repair_attempts=max_repair_attempts)
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return LocalSelfHealingWorkflow(nodes)

    graph = StateGraph(WorkflowState)
    graph.add_node("alert_listener", nodes.alert_listener)
    graph.add_node("log_reader", nodes.log_reader)
    graph.add_node("repo_inspector", nodes.repo_inspector)
    graph.add_node("root_cause_analyzer", nodes.root_cause_analyzer)
    graph.add_node("patch_author", nodes.patch_author)
    graph.add_node("local_tester", nodes.local_tester)
    graph.add_node("pr_author", nodes.pr_author)
    graph.add_node("finalizer", nodes.finalizer)

    graph.add_edge(START, "alert_listener")
    graph.add_edge("alert_listener", "log_reader")
    graph.add_edge("log_reader", "repo_inspector")
    graph.add_edge("repo_inspector", "root_cause_analyzer")
    graph.add_edge("root_cause_analyzer", "patch_author")
    graph.add_edge("patch_author", "local_tester")
    graph.add_conditional_edges(
        "local_tester",
        nodes.route_after_tests,
        {
            "patch_author": "patch_author",
            "pr_author": "pr_author",
            "finalizer": "finalizer",
        },
    )
    graph.add_edge("pr_author", "finalizer")
    graph.add_edge("finalizer", END)
    compiled = graph.compile()

    class SelfHealingCompiledWorkflow:
        def invoke(self, initial_state: Mapping[str, Any]) -> WorkflowState:
            result = compiled.invoke(_initial_state(initial_state, max_repair_attempts))
            return result

    return SelfHealingCompiledWorkflow()


def _initial_state(initial_state: Mapping[str, Any], max_repair_attempts: int) -> WorkflowState:
    return {
        "run_id": str(initial_state.get("run_id") or new_run_id()),
        "source_repo_path": str(initial_state.get("source_repo_path", "")),
        "repo_path": str(initial_state["repo_path"]),
        "repair_attempts": int(initial_state.get("repair_attempts", 0) or 0),
        "max_repair_attempts": int(initial_state.get("max_repair_attempts", max_repair_attempts)),
        "events": list(initial_state.get("events", [])),
        "tool_calls": list(initial_state.get("tool_calls", [])),
        "tool_results": list(initial_state.get("tool_results", [])),
        "loop_traces": list(initial_state.get("loop_traces", [])),
        "spans": list(initial_state.get("spans", [])),
        "healing_status": str(initial_state.get("healing_status", "started")),
    }
