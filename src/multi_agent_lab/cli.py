from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from multi_agent_lab.devops_graph import build_self_healing_workflow
from multi_agent_lab.observability import new_run_id, write_jsonl_trace


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="multi-agent-lab",
        description="Run the autonomous self-healing DevOps agent demo.",
    )
    parser.add_argument("--repo", type=Path, help="Repository to heal. Defaults to examples/broken_service.")
    parser.add_argument("--sandbox-dir", type=Path, help="Directory where the demo repo copy should be repaired.")
    parser.add_argument("--in-place", action="store_true", help="Patch --repo directly instead of copying it first.")
    parser.add_argument("--max-repair-attempts", type=int, default=2, help="Maximum patch/test attempts.")
    parser.add_argument("--trace-dir", type=Path, help="Write JSONL spans, loop events, and tool calls to this directory.")
    parser.add_argument("--json", action="store_true", help="Print the complete workflow state as JSON.")
    args = parser.parse_args(argv)

    run_id = new_run_id()
    source_repo = (args.repo or _default_demo_repo()).resolve()
    repo_path = source_repo if args.in_place else _prepare_sandbox(source_repo, args.sandbox_dir, run_id)

    workflow = build_self_healing_workflow(max_repair_attempts=args.max_repair_attempts)
    result: dict[str, Any] = workflow.invoke(
        {
            "run_id": run_id,
            "source_repo_path": str(source_repo),
            "repo_path": str(repo_path),
            "repair_attempts": 0,
            "max_repair_attempts": args.max_repair_attempts,
            "events": [],
            "tool_calls": [],
            "tool_results": [],
            "loop_traces": [],
            "spans": [],
        }
    )

    if args.trace_dir:
        trace_path = write_jsonl_trace(result, args.trace_dir)
        result["trace_path"] = str(trace_path)

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(result["final_report"])
        if args.trace_dir:
            print(f"\nTrace written to: {result['trace_path']}")


def _default_demo_repo() -> Path:
    return Path.cwd() / "examples" / "broken_service"


def _prepare_sandbox(source_repo: Path, sandbox_dir: Path | None, run_id: str) -> Path:
    base_dir = sandbox_dir or Path.cwd() / "runs" / f"self_healing_{run_id}"
    repo_path = base_dir / "repo"
    if repo_path.exists():
        shutil.rmtree(repo_path)
    shutil.copytree(
        source_repo,
        repo_path,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".git"),
    )
    return repo_path.resolve()
