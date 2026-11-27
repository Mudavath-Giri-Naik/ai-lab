"""The eight original Day 11 tests (API responses are mocked)."""

from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from day11 import (
    ExtractedInvoice,
    PromptBuilder,
    Runner,
    TicketPrediction,
    cost_usd,
    get_exchange_rate,
)


def test_ticket_schema() -> None:
    assert TicketPrediction(priority="High", reason="blocked").priority == "High"
    with pytest.raises(ValidationError):
        TicketPrediction(priority="Urgent", reason="blocked")


def test_invoice() -> None:
    assert ExtractedInvoice(invoice_id="I-1", currency="USD", total=125.5).total == 125.5
    with pytest.raises(ValidationError):
        ExtractedInvoice(invoice_id="I-1", currency="USD", total=-1)


def test_tool() -> None:
    assert get_exchange_rate("INR")["units_per_USD"] == 83
    with pytest.raises(ValueError):
        get_exchange_rate("XXX")


def test_cost() -> None:
    assert cost_usd(1000, 200, 0.3, 2.5) == pytest.approx(0.0008)


def runner(tmp_path: Path, responses: list[str]) -> Runner:
    class Fake:
        def create(self, **kwargs: Any) -> NS:
            return NS(
                usage=NS(prompt_tokens=100, completion_tokens=20),
                choices=[NS(message=NS(content=responses.pop(0)))],
            )

    return Runner(NS(chat=NS(completions=Fake())), "test-fixture", {"test-fixture": (0.3, 2.5)}, tmp_path / "log.jsonl", 5)


def test_retry_validates(tmp_path: Path) -> None:
    r = runner(tmp_path, ['{"priority":"invalid","reason":"x"}', '{"priority":"High","reason":"ok"}'])
    assert r.structured([], TicketPrediction, "test").priority == "High"
    assert r.calls == 2 and len(r.logs) == 2


def test_retry_exhaustion(tmp_path: Path) -> None:
    r = runner(tmp_path, ["{}", "{}"])
    assert r.structured([], TicketPrediction, "test") is None and r.calls == 2


def test_fewshot_and_xml() -> None:
    df = pd.DataFrame({
        "text": ["site down", "payment failed", "minor glitch", "color change"],
        "priority": ["Critical", "High", "Medium", "Low"],
    })
    p = PromptBuilder(df)
    assert "<examples>" in p.messages("site down <test>", True)[0]["content"]
    assert "&lt;test&gt;" in p.messages("site down <test>", True)[1]["content"]
    assert "<examples>" not in p.messages("site down", False)[0]["content"]


def test_request_budget(tmp_path: Path) -> None:
    r = runner(tmp_path, ["{}"])
    r.max_calls = 0
    with pytest.raises(RuntimeError, match="budget"):
        r.call([], "test")
