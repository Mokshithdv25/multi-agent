from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class AgentEvent(TypedDict):
    agent: str
    summary: str


class ToolCallRecord(TypedDict):
    id: str
    agent: str
    name: str
    args: dict[str, object]
    iteration: int


class ToolResultRecord(TypedDict):
    id: str
    agent: str
    name: str
    ok: bool
    output: str
    duration_ms: float


class AgentLoopRecord(TypedDict):
    run_id: str
    agent: str
    iteration: int
    action: str
    tool_calls: list[str]
    observation_count: int


class TraceSpan(TypedDict):
    run_id: str
    node: str
    agent: str
    duration_ms: float
    input_chars: int
    output_chars: int
    tool_call_count: int
    status: str


class WorkflowState(TypedDict, total=False):
    run_id: str
    request: str
    context: str
    source_repo_path: str
    repo_path: str
    alert: str
    error_log: str
    inspected_files: dict[str, str]
    diagnosis: str
    patch_plan: str
    patch_diff: str
    test_status: str
    test_output: str
    pr_url: str
    pr_markdown: str
    repair_attempts: int
    max_repair_attempts: int
    healing_status: str
    route_plan: str
    plan: str
    research: str
    strategy: str
    draft: str
    critique: str
    quality_score: float
    revision: int
    final_report: str
    events: Annotated[list[AgentEvent], operator.add]
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    tool_results: Annotated[list[ToolResultRecord], operator.add]
    loop_traces: Annotated[list[AgentLoopRecord], operator.add]
    spans: Annotated[list[TraceSpan], operator.add]
