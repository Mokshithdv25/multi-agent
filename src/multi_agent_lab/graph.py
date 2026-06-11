from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from multi_agent_lab.agents import WorkflowNodes, merge_state
from multi_agent_lab.llm import HeuristicLLM, TextLLM
from multi_agent_lab.observability import new_run_id
from multi_agent_lab.state import WorkflowState


@dataclass
class LocalWorkflow:
    """Small local runner that mirrors the LangGraph edges for offline use."""

    nodes: WorkflowNodes

    def invoke(self, initial_state: Mapping[str, Any]) -> WorkflowState:
        state: WorkflowState = {
            "run_id": str(initial_state.get("run_id") or new_run_id()),
            "request": str(initial_state.get("request", "")),
            "context": str(initial_state.get("context", "")),
            "revision": int(initial_state.get("revision", 0) or 0),
            "events": list(initial_state.get("events", [])),
            "tool_calls": list(initial_state.get("tool_calls", [])),
            "tool_results": list(initial_state.get("tool_results", [])),
            "loop_traces": list(initial_state.get("loop_traces", [])),
            "spans": list(initial_state.get("spans", [])),
        }
        for node in [
            self.nodes.supervisor,
            self.nodes.planner,
            self.nodes.researcher,
            self.nodes.strategist,
            self.nodes.writer,
            self.nodes.critic,
        ]:
            state = merge_state(state, node(state))

        while self.nodes.route_after_critique(state) == "reviser":
            state = merge_state(state, self.nodes.reviser(state))
            state = merge_state(state, self.nodes.critic(state))

        state = merge_state(state, self.nodes.finalizer(state))
        return state


def build_workflow(
    llm: TextLLM | None = None,
    *,
    min_score: float = 0.82,
    max_revisions: int = 1,
    max_agent_iterations: int = 2,
) -> Any:
    nodes = WorkflowNodes(
        llm=llm or HeuristicLLM(),
        min_score=min_score,
        max_revisions=max_revisions,
        max_agent_iterations=max_agent_iterations,
    )
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return LocalWorkflow(nodes)

    graph = StateGraph(WorkflowState)
    graph.add_node("supervisor", nodes.supervisor)
    graph.add_node("planner", nodes.planner)
    graph.add_node("researcher", nodes.researcher)
    graph.add_node("strategist", nodes.strategist)
    graph.add_node("writer", nodes.writer)
    graph.add_node("critic", nodes.critic)
    graph.add_node("reviser", nodes.reviser)
    graph.add_node("finalizer", nodes.finalizer)

    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "strategist")
    graph.add_edge("strategist", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        nodes.route_after_critique,
        {"reviser": "reviser", "finalizer": "finalizer"},
    )
    graph.add_edge("reviser", "critic")
    graph.add_edge("finalizer", END)
    return graph.compile()
