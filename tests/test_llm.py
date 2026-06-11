from multi_agent_lab.llm import HeuristicLLM, parse_score


def test_parse_json_score() -> None:
    score, critique = parse_score('{"score": 0.87, "notes": ["clear"], "missing": ["metrics"]}')

    assert score == 0.87
    assert "clear" in critique
    assert "metrics" in critique


def test_heuristic_planner_mentions_request() -> None:
    llm = HeuristicLLM()

    output = llm.complete(
        role="planner",
        instructions="",
        state={"request": "Launch an AI workflow assistant", "context": ""},
    )

    assert "Launch an AI workflow assistant" in output
