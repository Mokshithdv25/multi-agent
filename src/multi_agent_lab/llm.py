from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Protocol


class TextLLM(Protocol):
    def complete(
        self,
        *,
        role: str,
        instructions: str,
        state: Mapping[str, Any],
    ) -> str:
        """Return text for an agent role."""


@dataclass(frozen=True)
class HeuristicLLM:
    """Deterministic LLM substitute for offline demos and tests."""

    def complete(
        self,
        *,
        role: str,
        instructions: str,
        state: Mapping[str, Any],
    ) -> str:
        del instructions
        request = str(state.get("request", "")).strip()
        context = str(state.get("context", "")).strip()

        if role == "planner":
            return self._planner(request, context, state)
        if role == "supervisor":
            return self._supervisor(request)
        if role == "researcher":
            return self._researcher(request, context, state)
        if role == "strategist":
            return self._strategist(request, context, state)
        if role == "writer":
            return self._writer(state)
        if role == "critic":
            return self._critic(state)
        if role == "reviser":
            return self._reviser(state)
        return f"No heuristic response registered for role: {role}"

    def _supervisor(self, request: str) -> str:
        return "\n".join(
            [
                "Route plan: supervisor -> planner -> researcher -> strategist -> writer -> critic.",
                "Quality gate: critic can route to reviser before finalizer.",
                f"User request: {request or 'No request supplied.'}",
            ]
        )

    def _planner(self, request: str, context: str, state: Mapping[str, Any]) -> str:
        keywords = _keywords(f"{request} {context}", limit=6)
        return "\n".join(
            [
                "Objective: produce a concrete multi-stakeholder execution brief.",
                f"Primary request: {request or 'No request supplied.'}",
                f"Focus areas: {', '.join(keywords) if keywords else 'market, product, risks, execution'}.",
                _tool_block("Planner tool observations", state.get("agent_tool_results", [])),
                "Success criteria: clear sequencing, owner-ready actions, risk coverage, and measurable outcomes.",
            ]
        )

    def _researcher(self, request: str, context: str, state: Mapping[str, Any]) -> str:
        signals = _sentences(context, limit=4)
        if not signals:
            signals = _sentences(request, limit=2)
        observations = "\n".join(f"- {item}" for item in signals) or "- No explicit context was supplied."
        return "\n".join(
            [
                "Research observations:",
                observations,
                _tool_block("Research tool observations", state.get("agent_tool_results", [])),
                "Open questions:",
                "- Which customer segment has the highest urgency and budget?",
                "- What proof points can be collected in the first 30 days?",
            ]
        )

    def _strategist(self, request: str, context: str, state: Mapping[str, Any]) -> str:
        keywords = _keywords(f"{request} {context}", limit=5)
        wedge = keywords[0] if keywords else "early adopters"
        return "\n".join(
            [
                f"Positioning wedge: make {wedge} the first sharp use case rather than selling a broad platform.",
                "Rollout: start with a narrow pilot, instrument adoption, then expand into adjacent workflows.",
                "Operating model: assign one owner each for product, customer validation, integrations, and launch metrics.",
                "Decision rule: only scale channels that show repeatable activation and retention.",
                _tool_block("Strategy tool observations", state.get("agent_tool_results", [])),
            ]
        )

    def _writer(self, state: Mapping[str, Any]) -> str:
        return "\n\n".join(
            [
                "# Executive Brief",
                f"## Goal\n{state.get('request', 'No request supplied.')}",
                f"## Plan\n{state.get('plan', '')}",
                f"## Research\n{state.get('research', '')}",
                f"## Strategy\n{state.get('strategy', '')}",
                f"## Tool Evidence\n{_tool_block('Selected tool outputs', state.get('tool_results', []))}",
                "## Risks\n- Integration complexity can slow enterprise adoption.\n- Weak privacy messaging can block security review.\n- A broad launch can dilute the strongest initial use case.",
                "## Next Steps\n1. Validate the first buyer segment with five discovery calls.\n2. Define the pilot success metric and baseline.\n3. Build the minimum integration path needed for a credible trial.\n4. Prepare customer-facing privacy and data handling documentation.",
            ]
        )

    def _critic(self, state: Mapping[str, Any]) -> str:
        draft = str(state.get("draft", ""))
        score = 0.58
        checks = {
            "goal": "## Goal" in draft,
            "risks": "## Risks" in draft,
            "next_steps": "## Next Steps" in draft,
            "privacy": "privacy" in draft.lower(),
            "metrics": any(word in draft.lower() for word in ["metric", "measurable", "retention", "adoption"]),
            "tool_evidence": "## Tool Evidence" in draft,
        }
        score += sum(0.06 for passed in checks.values() if passed)
        revision = int(state.get("revision", 0) or 0)
        if revision:
            score += 0.06
        score = min(score, 0.96)
        missing = [name for name, passed in checks.items() if not passed]
        return json.dumps(
            {
                "score": round(score, 2),
                "notes": [
                    "The brief is structured and actionable.",
                    "Strengthen weak sections before using it as an external deliverable." if missing else "Ready for stakeholder review.",
                ],
                "missing": missing,
            }
        )

    def _reviser(self, state: Mapping[str, Any]) -> str:
        draft = str(state.get("draft", ""))
        critique = str(state.get("critique", ""))
        return "\n\n".join(
            [
                draft,
                "## Revision Pass",
                f"Critic guidance addressed: {critique}",
                "Additions: sharpened measurement plan, privacy language, owner accountability, and launch sequencing.",
                _tool_block("Revision tool observations", state.get("agent_tool_results", [])),
                "Governance: review customer data handling, integration permissions, and escalation paths before pilot expansion.",
            ]
        )


@dataclass
class LangChainLLM:
    """LangChain-backed adapter loaded lazily so tests do not require LLM packages."""

    model: str
    temperature: float = 0.0

    def __post_init__(self) -> None:
        try:
            from langchain.chat_models import init_chat_model
            from langchain_core.messages import HumanMessage, SystemMessage
        except ImportError as exc:
            raise RuntimeError(
                "LangChain mode requires optional dependencies. "
                'Install them with: python3 -m pip install -e ".[langchain]"'
            ) from exc

        self._human_message = HumanMessage
        self._system_message = SystemMessage
        self._model = init_chat_model(self.model, temperature=self.temperature)

    def complete(
        self,
        *,
        role: str,
        instructions: str,
        state: Mapping[str, Any],
    ) -> str:
        payload = json.dumps(dict(state), indent=2, default=str)
        response = self._model.invoke(
            [
                self._system_message(content=f"You are the {role} agent.\n\n{instructions}"),
                self._human_message(content=payload),
            ]
        )
        content = getattr(response, "content", response)
        if isinstance(content, list):
            return "\n".join(str(part) for part in content)
        return str(content)


def make_llm(kind: str, *, model: str | None = None, temperature: float = 0.0) -> TextLLM:
    if kind == "heuristic":
        return HeuristicLLM()
    if kind == "langchain":
        if not model:
            raise ValueError("--model is required when --llm langchain is used.")
        return LangChainLLM(model=model, temperature=temperature)
    raise ValueError(f"Unsupported LLM kind: {kind}")


def parse_score(payload: str) -> tuple[float, str]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        match = re.search(r"0(?:\.\d+)?|1(?:\.0+)?", payload)
        return (float(match.group(0)) if match else 0.0, payload)

    score = float(data.get("score", 0.0))
    notes = data.get("notes", [])
    missing = data.get("missing", [])
    readable = []
    if notes:
        readable.append("Notes: " + "; ".join(str(item) for item in notes))
    if missing:
        readable.append("Missing: " + ", ".join(str(item) for item in missing))
    return score, " ".join(readable) or payload


def _tool_block(title: str, records: object) -> str:
    if not isinstance(records, list) or not records:
        return f"{title}: no tool observations available."
    lines = [f"{title}:"]
    for record in records[-6:]:
        if not isinstance(record, dict):
            continue
        name = record.get("name", "tool")
        output = str(record.get("output", "")).strip()
        if output:
            lines.append(f"- {name}: {output}")
    return "\n".join(lines) if len(lines) > 1 else f"{title}: no tool observations available."


def _sentences(text: str, *, limit: int) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+-\s+", text.strip())
    cleaned = [part.strip(" -\n\t") for part in parts if part.strip(" -\n\t")]
    return cleaned[:limit]


def _keywords(text: str, *, limit: int) -> list[str]:
    stopwords = {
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
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text.lower())
    seen: set[str] = set()
    result: list[str] = []
    for word in words:
        if word in stopwords or word in seen:
            continue
        seen.add(word)
        result.append(word)
        if len(result) == limit:
            break
    return result
