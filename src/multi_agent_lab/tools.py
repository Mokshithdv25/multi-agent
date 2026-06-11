from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from multi_agent_lab.state import ToolCallRecord, ToolResultRecord

ToolFn = Callable[[Mapping[str, Any]], str]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    func: ToolFn


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        return "\n".join(f"- {tool.name}: {tool.description}" for tool in self._tools.values())

    def execute(self, call: ToolCallRecord) -> ToolResultRecord:
        started = time.perf_counter()
        tool = self._tools[call["name"]]
        try:
            output = tool.func(call["args"])
            ok = True
        except Exception as exc:  # pragma: no cover - defensive trace path
            output = f"{type(exc).__name__}: {exc}"
            ok = False
        return {
            "id": call["id"],
            "agent": call["agent"],
            "name": call["name"],
            "ok": ok,
            "output": output,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        }


def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolSpec(
                name="extract_keywords",
                description="Extract high-signal nouns and phrases from the request and context.",
                func=extract_keywords,
            ),
            ToolSpec(
                name="segment_hypotheses",
                description="Generate likely first customer segments and adoption hypotheses.",
                func=segment_hypotheses,
            ),
            ToolSpec(
                name="integration_map",
                description="Identify integrations, data boundaries, and trust concerns from context.",
                func=integration_map,
            ),
            ToolSpec(
                name="risk_register",
                description="Build a concise risk register with severity and mitigation.",
                func=risk_register,
            ),
            ToolSpec(
                name="metrics_plan",
                description="Propose activation, adoption, retention, and quality metrics.",
                func=metrics_plan,
            ),
        ]
    )


def extract_keywords(args: Mapping[str, Any]) -> str:
    text = _state_text(args)
    words = [
        word
        for word in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text.lower())
        if word not in _STOPWORDS
    ]
    counts = Counter(words)
    keywords = [word for word, _count in counts.most_common(10)]
    return "Keywords: " + (", ".join(keywords) if keywords else "no strong keywords found")


def segment_hypotheses(args: Mapping[str, Any]) -> str:
    text = _state_text(args).lower()
    segments = []
    if "sales" in text:
        segments.append("enterprise sales teams with high CRM admin load")
    if "engineer" in text:
        segments.append("sales engineering teams that need accurate technical handoffs")
    if "saas" in text:
        segments.append("B2B SaaS teams with repeatable discovery and demo motions")
    if not segments:
        segments.append("operators with frequent knowledge handoffs and measurable workflow pain")
    return "\n".join(
        [
            "Segment hypotheses:",
            *[f"- {segment}" for segment in segments[:3]],
            "Adoption hypothesis: win a narrow team first, prove saved time and follow-up quality, then expand by workflow adjacency.",
        ]
    )


def integration_map(args: Mapping[str, Any]) -> str:
    text = _state_text(args)
    lower = text.lower()
    integrations = [
        name
        for name in ["Salesforce", "HubSpot", "Slack", "Google Calendar", "Zoom", "Microsoft Teams"]
        if name.lower() in lower
    ]
    if not integrations:
        integrations = ["CRM", "calendar", "meeting transcript source"]
    return "\n".join(
        [
            "Integration map:",
            f"- Required systems: {', '.join(integrations)}",
            "- Data boundary: call notes, customer names, action items, CRM fields, and follow-up content.",
            "- Trust controls: least-privilege OAuth scopes, retention policy, audit trail, and export/delete workflow.",
        ]
    )


def risk_register(args: Mapping[str, Any]) -> str:
    text = _state_text(args).lower()
    risks = [
        ("Integration delay", "High", "Ship one CRM sync path first and mock the second until pilot pull is proven."),
        ("Security review friction", "High", "Prepare data-flow documentation, retention controls, and permission boundaries early."),
        ("Weak adoption signal", "Medium", "Instrument activation, weekly active usage, and completed follow-up tasks from day one."),
    ]
    if "enterprise" in text:
        risks.append(("Procurement drag", "Medium", "Start with team-level pilots and reuse security artifacts across accounts."))
    return "\n".join(f"- {name} [{severity}]: {mitigation}" for name, severity, mitigation in risks)


def metrics_plan(args: Mapping[str, Any]) -> str:
    return "\n".join(
        [
            "Metrics plan:",
            "- Activation: first connected CRM account and first accepted AI-generated summary.",
            "- Adoption: weekly active sellers, notes accepted per meeting, and CRM fields updated.",
            "- Retention: four-week repeat usage by account team and expansion to adjacent roles.",
            "- Quality: edit distance on summaries, user correction rate, and missed follow-up rate.",
        ]
    )


def _state_text(args: Mapping[str, Any]) -> str:
    parts = [
        str(args.get("request", "")),
        str(args.get("context", "")),
        str(args.get("plan", "")),
        str(args.get("research", "")),
        str(args.get("strategy", "")),
        str(args.get("draft", "")),
    ]
    return "\n".join(part for part in parts if part)


_STOPWORDS = {
    "about",
    "after",
    "again",
    "and",
    "are",
    "because",
    "create",
    "for",
    "from",
    "into",
    "launch",
    "must",
    "plan",
    "that",
    "the",
    "this",
    "with",
    "your",
}
