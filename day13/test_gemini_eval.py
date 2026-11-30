from __future__ import annotations

import pytest
from gemini_eval import (
    MAX_ATTEMPTS,
    Reply,
    Usage,
    build_prompt,
    cost_usd,
    generate,
    grade,
    parse_reply,
)


class FakeClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def complete(self, model: str, system: str, user: str) -> tuple[str, Usage]:
        self.calls += 1
        item = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(item, Exception):
            raise item
        return str(item), Usage(prompt_tokens=100, completion_tokens=20)


def test_prompt_contains_ids() -> None:
    p = build_prompt("Q?", [("a:1", "text one"), ("b:1", "text two")])
    assert "[a:1] text one" in p and p.endswith("Question: Q?")


def test_parse_reply_plain_and_fenced() -> None:
    assert parse_reply('{"answer": "x", "citation": "a:1"}').citation == "a:1"
    assert parse_reply('```json\n{"answer": "x", "citation": null}\n```').citation is None


def test_grade_answerable_and_refusal() -> None:
    ok = Reply(answer="You get 18 days of leave.", citation="annual_leave:1")
    assert grade("q", "annual_leave", "18 days", ["annual_leave:1"], ok)[3] is True
    wrong_cite = Reply(answer="You get 18 days.", citation="sick_leave:1")
    assert grade("q", "annual_leave", "18 days", ["annual_leave:1"], wrong_cite)[3] is False
    refusal = Reply(answer="I don't know.", citation=None)
    assert grade("q", None, None, [], refusal)[3] is True
    hallucination = Reply(answer="Canberra.", citation="annual_leave:1")
    assert grade("q", None, None, [], hallucination)[3] is False
    assert grade("q", "x", "y", ["x:1"], None)[3] is False


def test_retries_are_bounded() -> None:
    c = FakeClient([RuntimeError("429")])
    g = generate(c, "m", "p", sleep=0)
    assert c.calls == MAX_ATTEMPTS and g.reply is None and g.error is not None


def test_retry_then_success() -> None:
    c = FakeClient([RuntimeError("503"), '{"answer": "ok", "citation": "a:1"}'])
    g = generate(c, "m", "p", sleep=0)
    assert c.calls == 2 and g.reply is not None and g.error is None


def test_bad_json_not_retried() -> None:
    c = FakeClient(["not json"])
    g = generate(c, "m", "p", sleep=0)
    assert c.calls == 1 and g.error is not None and g.error.startswith("bad_json")


def test_cost() -> None:
    assert cost_usd(Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000), {"input": 0.3, "output": 2.5}) == pytest.approx(2.8)
