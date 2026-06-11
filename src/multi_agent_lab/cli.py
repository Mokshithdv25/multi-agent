from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from multi_agent_lab.graph import build_workflow
from multi_agent_lab.llm import make_llm
from multi_agent_lab.observability import new_run_id, write_jsonl_trace


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="multi-agent-lab",
        description="Run a LangGraph-ready multi-agent strategy brief workflow.",
    )
    parser.add_argument("--request", required=True, help="The task or brief the agents should solve.")
    parser.add_argument("--context", default="", help="Inline context for the agents.")
    parser.add_argument("--context-file", type=Path, help="Optional markdown or text file with extra context.")
    parser.add_argument(
        "--llm",
        choices=["heuristic", "langchain"],
        default="heuristic",
        help="LLM backend. Heuristic mode is deterministic and offline.",
    )
    parser.add_argument("--model", help="LangChain model identifier, for example openai:gpt-4.1-mini.")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature for LangChain mode.")
    parser.add_argument("--min-score", type=float, default=0.82, help="Critic score required to skip revision.")
    parser.add_argument("--max-revisions", type=int, default=1, help="Maximum critic-driven revision passes.")
    parser.add_argument("--max-agent-iterations", type=int, default=2, help="Maximum loop iterations per agent node.")
    parser.add_argument("--trace-dir", type=Path, help="Write JSONL spans, loop events, and tool calls to this directory.")
    parser.add_argument("--json", action="store_true", help="Print the complete workflow state as JSON.")
    args = parser.parse_args(argv)

    context = args.context
    if args.context_file:
        context_from_file = args.context_file.read_text(encoding="utf-8")
        context = "\n\n".join(part for part in [context, context_from_file] if part)

    llm = make_llm(args.llm, model=args.model, temperature=args.temperature)
    workflow = build_workflow(
        llm,
        min_score=args.min_score,
        max_revisions=args.max_revisions,
        max_agent_iterations=args.max_agent_iterations,
    )
    result: dict[str, Any] = workflow.invoke(
        {
            "run_id": new_run_id(),
            "request": args.request,
            "context": context,
            "revision": 0,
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
