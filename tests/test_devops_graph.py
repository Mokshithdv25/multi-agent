from __future__ import annotations

import shutil
from pathlib import Path

from multi_agent_lab.devops_graph import build_self_healing_workflow
from multi_agent_lab.observability import new_run_id, write_jsonl_trace


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "broken_service"


def test_self_healing_workflow_patches_tests_and_opens_pr(tmp_path) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    run_id = new_run_id()
    workflow = build_self_healing_workflow(max_repair_attempts=2)

    result = workflow.invoke(
        {
            "run_id": run_id,
            "source_repo_path": str(FIXTURE),
            "repo_path": str(repo),
            "repair_attempts": 0,
            "max_repair_attempts": 2,
            "events": [],
            "tool_calls": [],
            "tool_results": [],
            "loop_traces": [],
            "spans": [],
        }
    )

    assert result["healing_status"] == "pull_request_opened"
    assert result["test_status"] == "passed"
    assert "orders.calculate_order_total" in (repo / "app.py").read_text(encoding="utf-8")
    assert "Fix self-healing deployment regression" in result["pr_markdown"]
    assert "mcp.sandbox.apply_patch" in {call["name"] for call in result["tool_calls"]}
    assert "mcp.sandbox.run_tests" in {call["name"] for call in result["tool_calls"]}
    assert "## MCP Tool Trace" in result["final_report"]


def test_self_healing_trace_export(tmp_path) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    workflow = build_self_healing_workflow(max_repair_attempts=2)

    result = workflow.invoke(
        {
            "run_id": "trace-test",
            "source_repo_path": str(FIXTURE),
            "repo_path": str(repo),
            "repair_attempts": 0,
            "max_repair_attempts": 2,
            "events": [],
            "tool_calls": [],
            "tool_results": [],
            "loop_traces": [],
            "spans": [],
        }
    )
    trace_path = write_jsonl_trace(result, tmp_path / "traces")
    text = trace_path.read_text(encoding="utf-8")

    assert '"type": "span"' in text
    assert '"type": "tool_call"' in text
    assert '"mcp.github.create_pull_request"' in text
