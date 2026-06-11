from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from multi_agent_lab.state import TraceSpan, WorkflowState


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def measure_span(
    *,
    run_id: str,
    node: str,
    agent: str,
    started: float,
    state: Mapping[str, Any],
    output: Mapping[str, Any],
    status: str = "ok",
) -> TraceSpan:
    return {
        "run_id": run_id,
        "node": node,
        "agent": agent,
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "input_chars": len(json.dumps(dict(state), default=str)),
        "output_chars": len(json.dumps(dict(output), default=str)),
        "tool_call_count": len(output.get("tool_calls", [])),
        "status": status,
    }


def write_jsonl_trace(state: WorkflowState, trace_dir: Path) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    run_id = state.get("run_id") or new_run_id()
    trace_path = trace_dir / f"{run_id}.jsonl"
    records: list[dict[str, Any]] = []
    for span in state.get("spans", []):
        records.append({"type": "span", **span})
    for loop in state.get("loop_traces", []):
        records.append({"type": "agent_loop", **loop})
    for call in state.get("tool_calls", []):
        records.append({"type": "tool_call", **call})
    for result in state.get("tool_results", []):
        records.append({"type": "tool_result", **result})
    for event in state.get("events", []):
        records.append({"type": "event", "run_id": run_id, **event})

    with trace_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    return trace_path
