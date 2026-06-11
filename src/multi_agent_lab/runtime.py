from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

from multi_agent_lab.llm import TextLLM
from multi_agent_lab.observability import measure_span
from multi_agent_lab.state import AgentLoopRecord, ToolCallRecord, ToolResultRecord, TraceSpan, WorkflowState
from multi_agent_lab.tools import ToolRegistry, default_registry


@dataclass(frozen=True)
class AgentProfile:
    name: str
    objective: str
    tools: tuple[str, ...]
    output_key: str


@dataclass
class AgentRun:
    output_key: str
    output: str
    tool_calls: list[ToolCallRecord]
    tool_results: list[ToolResultRecord]
    loop_traces: list[AgentLoopRecord]
    span: TraceSpan

    def as_update(self) -> WorkflowState:
        return {
            self.output_key: self.output,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
            "loop_traces": self.loop_traces,
            "spans": [self.span],
        }


class ToolCallingAgentRuntime:
    """Provider-neutral agent loop with explicit tool calls and observations."""

    def __init__(
        self,
        llm: TextLLM,
        *,
        registry: ToolRegistry | None = None,
        max_iterations: int = 2,
    ) -> None:
        self.llm = llm
        self.registry = registry or default_registry()
        self.max_iterations = max_iterations

    def run(self, profile: AgentProfile, state: WorkflowState, *, node: str | None = None) -> AgentRun:
        started = time.perf_counter()
        run_id = str(state.get("run_id", "local"))
        tool_calls: list[ToolCallRecord] = []
        tool_results: list[ToolResultRecord] = []
        loop_traces: list[AgentLoopRecord] = []

        for iteration in range(1, self.max_iterations + 1):
            planned = self._plan_tool_calls(profile, state, iteration)
            if not planned:
                loop_traces.append(
                    {
                        "run_id": run_id,
                        "agent": profile.name,
                        "iteration": iteration,
                        "action": "synthesize_final_answer",
                        "tool_calls": [],
                        "observation_count": len(tool_results),
                    }
                )
                break

            tool_calls.extend(planned)
            observations = [self.registry.execute(call) for call in planned]
            tool_results.extend(observations)
            loop_traces.append(
                {
                    "run_id": run_id,
                    "agent": profile.name,
                    "iteration": iteration,
                    "action": "call_tools",
                    "tool_calls": [call["name"] for call in planned],
                    "observation_count": len(tool_results),
                }
            )

        enriched_state: dict[str, Any] = dict(state)
        enriched_state["available_tools"] = self.registry.describe()
        enriched_state["agent_tool_results"] = [
            result for result in tool_results if result["agent"] == profile.name
        ]
        output = self.llm.complete(
            role=profile.name,
            instructions=profile.objective,
            state=enriched_state,
        )
        update = {
            profile.output_key: output,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "loop_traces": loop_traces,
        }
        span = measure_span(
            run_id=run_id,
            node=node or profile.name,
            agent=profile.name,
            started=started,
            state=state,
            output=update,
        )
        return AgentRun(
            output_key=profile.output_key,
            output=output,
            tool_calls=tool_calls,
            tool_results=tool_results,
            loop_traces=loop_traces,
            span=span,
        )

    def _plan_tool_calls(
        self,
        profile: AgentProfile,
        state: WorkflowState,
        iteration: int,
    ) -> list[ToolCallRecord]:
        if iteration > 1:
            return []
        return [
            {
                "id": f"{profile.name}-{iteration}-{index}-{tool_name}",
                "agent": profile.name,
                "name": tool_name,
                "args": _compact_tool_args(state),
                "iteration": iteration,
            }
            for index, tool_name in enumerate(profile.tools, start=1)
        ]


def _compact_tool_args(state: WorkflowState) -> dict[str, object]:
    keys = ["request", "context", "route_plan", "plan", "research", "strategy", "draft"]
    compact: dict[str, object] = {}
    for key in keys:
        value = state.get(key)
        if value is None:
            continue
        text = str(value)
        compact[key] = text[:2000] + "...[truncated]" if len(text) > 2000 else text
    return compact
