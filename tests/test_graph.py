from multi_agent_lab.graph import LocalWorkflow, build_workflow
from multi_agent_lab.llm import HeuristicLLM
from multi_agent_lab.observability import write_jsonl_trace


def test_workflow_returns_final_report() -> None:
    workflow = build_workflow(HeuristicLLM(), min_score=0.8, max_revisions=1)

    result = workflow.invoke(
        {
            "request": "Create a launch plan for an AI meeting-notes assistant for enterprise sales teams.",
            "context": "Must mention privacy, CRM sync, onboarding, adoption, and retention.",
            "events": [],
        }
    )

    assert result["quality_score"] >= 0.8
    assert "# Executive Brief" in result["final_report"]
    assert "Agent trace" in result["final_report"]
    assert "Agent loop trace" in result["final_report"]
    assert "Tool call trace" in result["final_report"]
    assert result["tool_calls"]
    assert result["tool_results"]
    assert result["loop_traces"]
    assert result["spans"]
    assert "tool_calls" not in result["tool_calls"][0]["args"]
    assert [event["agent"] for event in result["events"]][:6] == [
        "supervisor",
        "planner",
        "researcher",
        "strategist",
        "writer",
        "critic",
    ]


def test_workflow_revises_when_score_threshold_is_high() -> None:
    workflow = build_workflow(HeuristicLLM(), min_score=0.95, max_revisions=1)

    result = workflow.invoke(
        {
            "request": "Create a partner launch plan.",
            "context": "Include compliance, privacy, metrics, and owner accountability.",
            "events": [],
        }
    )

    assert result["revision"] == 1
    assert "## Revision Pass" in result["final_report"]
    assert result["quality_score"] <= 0.96


def test_local_fallback_runner_shape() -> None:
    workflow = build_workflow(HeuristicLLM())

    assert hasattr(workflow, "invoke")
    if isinstance(workflow, LocalWorkflow):
        assert workflow.nodes.min_score == 0.82


def test_trace_export_writes_jsonl(tmp_path) -> None:
    workflow = build_workflow(HeuristicLLM(), min_score=0.8)
    result = workflow.invoke(
        {
            "request": "Create a launch plan.",
            "context": "Mention privacy and adoption metrics.",
            "events": [],
        }
    )

    trace_path = write_jsonl_trace(result, tmp_path)
    text = trace_path.read_text(encoding="utf-8")

    assert '"type": "span"' in text
    assert '"type": "tool_call"' in text
    assert '"type": "agent_loop"' in text
