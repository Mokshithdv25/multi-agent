from __future__ import annotations

import shutil
from pathlib import Path

from multi_agent_lab.mcp_sim import create_mcp_client


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "broken_service"


def test_mcp_lists_and_calls_tools(tmp_path) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    client = create_mcp_client(repo)

    tools = client.list_tools()["tools"]
    tool_names = {tool["name"] for tool in tools}

    assert "github.get_failed_action" in tool_names
    assert "sandbox.run_tests" in tool_names

    alert = client.call_tool("github.get_failed_action", {})

    assert "deploy-production" in alert["content"]


def test_mcp_patch_tool_is_sandboxed(tmp_path) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    client = create_mcp_client(repo)

    result = client.call_tool(
        "sandbox.apply_patch",
        {
            "path": "app.py",
            "find": "orders.calculate_total",
            "replace": "orders.calculate_order_total",
        },
    )

    assert result["ok"] is True
    assert "-    subtotal = orders.calculate_total(items)" in result["diff"]
    assert "orders.calculate_order_total" in (repo / "app.py").read_text(encoding="utf-8")
