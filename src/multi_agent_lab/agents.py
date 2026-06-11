from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

from multi_agent_lab.llm import TextLLM, parse_score
from multi_agent_lab.observability import measure_span
from multi_agent_lab.runtime import AgentProfile, ToolCallingAgentRuntime
from multi_agent_lab.state import AgentEvent, WorkflowState


def _event(agent: str, summary: str) -> list[AgentEvent]:
    return [{"agent": agent, "summary": summary}]


def _summarize(text: str, *, limit: int = 120) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


@dataclass
class WorkflowNodes:
    llm: TextLLM
    min_score: float = 0.82
    max_revisions: int = 1
    max_agent_iterations: int = 2

    def __post_init__(self) -> None:
        self.runtime = ToolCallingAgentRuntime(
            self.llm,
            max_iterations=self.max_agent_iterations,
        )

    def supervisor(self, state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        output = self.llm.complete(
            role="supervisor",
            instructions=(
                "Route the work across specialist agents and define the quality gate. "
                "Return a short plan that makes orchestration explicit."
            ),
            state=state,
        )
        update: WorkflowState = {
            "route_plan": output,
            "events": _event("supervisor", _summarize(output)),
        }
        update["spans"] = [
            measure_span(
                run_id=str(state.get("run_id", "local")),
                node="supervisor",
                agent="supervisor",
                started=started,
                state=state,
                output=update,
            )
        ]
        return update

    def planner(self, state: WorkflowState) -> WorkflowState:
        run = self.runtime.run(
            AgentProfile(
                name="planner",
                objective=(
                    "Break the request into objectives, constraints, workstreams, and success criteria. "
                    "Be concise and operational."
                ),
                tools=("extract_keywords", "segment_hypotheses"),
                output_key="plan",
            ),
            state=state,
            node="planner",
        )
        update = run.as_update()
        update["events"] = _event("planner", _summarize(run.output))
        return update

    def researcher(self, state: WorkflowState) -> WorkflowState:
        run = self.runtime.run(
            AgentProfile(
                name="researcher",
                objective=(
                    "Extract useful facts from the provided context, identify assumptions, and list open questions. "
                    "Do not fabricate external facts."
                ),
                tools=("integration_map", "extract_keywords"),
                output_key="research",
            ),
            state=state,
            node="researcher",
        )
        update = run.as_update()
        update["events"] = _event("researcher", _summarize(run.output))
        return update

    def strategist(self, state: WorkflowState) -> WorkflowState:
        run = self.runtime.run(
            AgentProfile(
                name="strategist",
                objective=(
                    "Turn the plan and research into a launch or execution strategy. "
                    "Include sequencing, target users, measurement, and risks."
                ),
                tools=("metrics_plan", "risk_register"),
                output_key="strategy",
            ),
            state=state,
            node="strategist",
        )
        update = run.as_update()
        update["events"] = _event("strategist", _summarize(run.output))
        return update

    def writer(self, state: WorkflowState) -> WorkflowState:
        run = self.runtime.run(
            AgentProfile(
                name="writer",
                objective=(
                    "Write a clear markdown executive brief from the plan, research, and strategy. "
                    "Use concrete sections and action-oriented language."
                ),
                tools=("metrics_plan",),
                output_key="draft",
            ),
            state=state,
            node="writer",
        )
        update = run.as_update()
        update["events"] = _event("writer", _summarize(run.output))
        return update

    def critic(self, state: WorkflowState) -> WorkflowState:
        run = self.runtime.run(
            AgentProfile(
                name="critic",
                objective=(
                    "Evaluate the draft as JSON with score, notes, and missing fields. "
                    "The score must be a number from 0 to 1."
                ),
                tools=("risk_register",),
                output_key="critique",
            ),
            state=state,
            node="critic",
        )
        output = run.output
        score, critique = parse_score(output)
        update = run.as_update()
        update.update(
            {
                "quality_score": score,
                "critique": critique,
                "events": _event("critic", f"score={score:.2f}; {_summarize(critique)}"),
            }
        )
        return update

    def reviser(self, state: WorkflowState) -> WorkflowState:
        run = self.runtime.run(
            AgentProfile(
                name="reviser",
                objective=(
                    "Revise the draft using the critic's feedback. Keep the useful structure and add missing details."
                ),
                tools=("risk_register", "metrics_plan"),
                output_key="draft",
            ),
            state=state,
            node="reviser",
        )
        revision = int(state.get("revision", 0) or 0) + 1
        update = run.as_update()
        update.update(
            {
                "revision": revision,
                "events": _event("reviser", f"revision={revision}; {_summarize(run.output)}"),
            }
        )
        return update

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
                str(state.get("draft", "")),
                "---",
                f"Run ID: {state.get('run_id', 'local')}",
                f"Critic score: {float(state.get('quality_score', 0.0)):.2f}",
                f"Revision count: {int(state.get('revision', 0) or 0)}",
                f"Tool calls: {len(state.get('tool_calls', []))}",
                f"Trace spans: {len(state.get('spans', [])) + 1}",
                "Agent trace:",
                "\n".join(
                    f"- {event['agent']}: {event['summary']}"
                    for event in state.get("events", [])
                ),
                "Agent loop trace:",
                loop_trace,
                "Tool call trace:",
                tool_trace,
            ]
        )
        update: WorkflowState = {
            "final_report": report,
            "events": _event("finalizer", "report assembled"),
        }
        update["spans"] = [
            measure_span(
                run_id=str(state.get("run_id", "local")),
                node="finalizer",
                agent="finalizer",
                started=started,
                state=state,
                output=update,
            )
        ]
        return update

    def route_after_critique(self, state: WorkflowState) -> str:
        score = float(state.get("quality_score", 0.0) or 0.0)
        revision = int(state.get("revision", 0) or 0)
        if score < self.min_score and revision < self.max_revisions:
            return "reviser"
        return "finalizer"


def merge_state(state: Mapping[str, Any], update: Mapping[str, Any]) -> WorkflowState:
    merged: dict[str, Any] = dict(state)
    append_keys = {"events", "tool_calls", "tool_results", "loop_traces", "spans"}
    for key, value in update.items():
        if key in append_keys:
            merged[key] = [*merged.get(key, []), *value]
        else:
            merged[key] = value
    return merged
