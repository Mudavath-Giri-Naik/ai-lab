"""Mocked tests for error handling, bounded retries, secret safety and resumability."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pandas as pd
import pytest

from day11 import (
    ApiCallError,
    BudgetExceeded,
    ItemStore,
    PromptBuilder,
    Runner,
    Session,
    TicketPrediction,
    register_secret,
    run_activity,
    sanitize,
    write_json,
)

OK_JSON = '{"priority":"High","reason":"blocked"}'


class HttpErr(Exception):
    def __init__(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        super().__init__(f"Error code: {status}")
        self.status_code = status
        self.body = body
        self.response = NS(headers=headers or {})


def ok(content: str = OK_JSON, prompt: int = 100, completion: int = 20, total: int | None = None) -> NS:
    return NS(
        usage=NS(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total),
        choices=[NS(message=NS(content=content), finish_reason="stop")],
    )


def make_runner(tmp_path: Path, script: list[Any], **kw: Any) -> tuple[Runner, list[float]]:
    queue = list(script)
    sleeps: list[float] = []

    class Fake:
        def create(self, **_: Any) -> NS:
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    runner = Runner(
        NS(chat=NS(completions=Fake())), "m1", {"m1": (0.3, 2.5), "m2": (0.25, 1.5)}, tmp_path / "calls.jsonl", 20,
        sleep=sleeps.append, notify=lambda _: None, **kw,
    )
    return runner, sleeps


def err503() -> HttpErr:
    return HttpErr(503, [{"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}}])


def test_transient_503_is_retried_and_logged(tmp_path: Path) -> None:
    r, sleeps = make_runner(tmp_path, [err503(), ok()])
    assert r.call([], "t").content == OK_JSON
    assert r.calls == 2 and len(sleeps) == 1
    first, second = r.logs
    assert first["ok"] is False and first["http_status"] == 503 and first["model"] == "m1"
    assert "UNAVAILABLE" in first["reason"] and second["ok"] is True and second["attempt"] == 2


def test_retries_are_bounded(tmp_path: Path) -> None:
    r, sleeps = make_runner(tmp_path, [err503(), err503(), err503(), err503()], max_attempts=3)
    with pytest.raises(ApiCallError) as exc:
        r.call([], "t")
    assert r.calls == 3 and len(sleeps) == 2
    assert exc.value.status == 503 and "model=m1" in str(exc.value)


def test_404_is_not_retried_and_reports_status_model_reason(tmp_path: Path) -> None:
    body = [{"error": {"code": 404, "status": "NOT_FOUND", "message": "model is no longer available to new users"}}]
    r, sleeps = make_runner(tmp_path, [HttpErr(404, body)])
    with pytest.raises(ApiCallError) as exc:
        r.call([], "t", model="m2")
    text = str(exc.value)
    assert "HTTP 404" in text and "model=m2" in text and "NOT_FOUND" in text and "no longer available" in text
    assert r.calls == 1 and not sleeps and r.logs[0]["http_status"] == 404


def test_retry_after_header_is_honoured(tmp_path: Path) -> None:
    rate = HttpErr(429, [{"error": {"status": "RESOURCE_EXHAUSTED", "message": "slow down"}}], {"retry-after": "7"})
    r, sleeps = make_runner(tmp_path, [rate, ok()])
    r.call([], "t")
    assert 7 <= sleeps[0] <= 7.8
    assert r.min_interval >= 1.0  # throttles the rest of the run after a 429


def test_per_minute_quota_is_retried_after_the_advised_delay(tmp_path: Path) -> None:
    body = [{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota. Please retry in 31.4s.",
                       "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "quotaValue": "15"}]},
                                   {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "31s"}]}}]
    r, sleeps = make_runner(tmp_path, [HttpErr(429, body), ok()])
    assert r.call([], "t").content == OK_JSON
    assert 31 <= sleeps[0] <= 35 and "PerMinute" in r.logs[0]["reason"]


def test_daily_quota_is_fatal_and_not_retried(tmp_path: Path) -> None:
    body = [{"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for GenerateRequestsPerDayPerProject"}}]
    r, sleeps = make_runner(tmp_path, [HttpErr(429, body)])
    with pytest.raises(ApiCallError) as exc:
        r.call([], "t")
    assert exc.value.fatal and r.calls == 1 and not sleeps


def test_secrets_never_reach_logs_or_errors(tmp_path: Path) -> None:
    secret = "AIzaFAKEFAKEFAKEFAKEFAKEFAKE12345"
    register_secret(secret)
    body = [{"error": {"status": "INVALID_ARGUMENT", "message": f"bad key {secret} in ?key={secret}"}}]
    r, _ = make_runner(tmp_path, [HttpErr(400, body)])
    with pytest.raises(ApiCallError) as exc:
        r.call([], "t")
    assert secret not in str(exc.value) and secret not in (tmp_path / "calls.jsonl").read_text()
    assert "AIza" not in sanitize("x AIzaSyAAAAAAAAAAAAAAAAAAAAAAAAAAAA y Bearer abcdefghijklmnop")


def test_thinking_tokens_are_billed_as_output(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [ok(prompt=100, completion=20, total=220)])
    r.call([], "t")
    rec = r.logs[0]
    assert rec["reasoning_tokens"] == 100 and rec["output_tokens"] == 120
    assert rec["cost_usd"] == pytest.approx((100 * 0.3 + 120 * 2.5) / 1e6)


def test_missing_usage_is_an_error_not_zero_cost(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [NS(usage=None, choices=[NS(message=NS(content="x"))])])
    with pytest.raises(ApiCallError, match="token usage"):
        r.call([], "t")


def test_cost_cap_stops_before_the_next_request(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [ok(), ok()], max_cost_usd=1e-9)
    r.call([], "t")
    with pytest.raises(BudgetExceeded, match="Cost cap"):
        r.call([], "t")


def test_item_store_resumes_and_tolerates_truncated_line(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    store = ItemStore(path)
    store.put("a|1", {"v": 1})
    with path.open("a", encoding="utf-8") as f:
        f.write('{"key": "a|2", "v"')  # crash mid-write
    again = ItemStore(path)
    assert again.get("a|1")["v"] == 1 and again.get("a|2") is None and again.skipped_lines == 1


def test_write_json_is_atomic(tmp_path: Path) -> None:
    write_json(tmp_path / "x.json", {"a": 1})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1}
    assert not list(tmp_path.glob("*.tmp"))


def make_session(tmp_path: Path, runner: Runner) -> Session:
    train = pd.DataFrame({"text": ["site down", "pay fail", "glitch", "colour"], "priority": ["Critical", "High", "Medium", "Low"]})
    test = pd.DataFrame({"ticket_id": ["T1", "T2", "T3"], "text": ["site down now", "pay failed", "colour"], "priority": ["Critical", "High", "Low"]})
    return Session(runner, ItemStore(tmp_path / "items.jsonl"), PromptBuilder(train), test, {"accuracy": 0.3}, [], tmp_path,
                   "m1", "m2", 1, 0, {"full_test_set": True, "split_source": "test"})


def test_failed_activity_keeps_earlier_results(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [])
    s = make_session(tmp_path, r)
    assert run_activity(s, "invoice", lambda: {"ok": 1}, "invoice", False)

    def boom() -> None:
        raise ApiCallError(404, "m2", "NOT_FOUND: gone")

    assert run_activity(s, "tool", boom, "tool", False) is False
    saved = json.loads((tmp_path / "live_activities.json").read_text())
    assert saved["invoice"] == {"ok": 1}
    assert saved["activity_status"]["invoice"]["state"] == "complete"
    assert saved["activity_status"]["tool"]["state"] == "failed" and saved["activity_status"]["tool"]["http_status"] == 404
    assert "tool" not in saved


def test_fatal_error_aborts_but_saves(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [])
    s = make_session(tmp_path, r)

    def quota() -> None:
        raise ApiCallError(429, "m1", "quota", fatal=True)

    with pytest.raises(ApiCallError):
        run_activity(s, "evaluation", quota, "", False)
    assert json.loads((tmp_path / "live_activities.json").read_text())["activity_status"]["evaluation"]["state"] == "failed"


def test_evaluation_resumes_without_new_api_calls(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [ok() for _ in range(6)])
    s = make_session(tmp_path, r)
    s.act_evaluation()
    assert r.calls == 6
    comparison = json.loads((tmp_path / "comparison.json").read_text())
    assert comparison["status"] == "complete" and len(comparison["llm_runs"]) == 2

    r2, _ = make_runner(tmp_path, [])  # any API call would raise IndexError
    s2 = make_session(tmp_path, r2)
    s2.act_evaluation()
    assert r2.calls == 0


def test_evaluation_crash_midway_then_resume(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [ok(), ok(), HttpErr(401, [{"error": {"status": "UNAUTHENTICATED", "message": "no"}}])])
    s = make_session(tmp_path, r)
    with pytest.raises(ApiCallError):
        s.act_evaluation()
    assert len(s.store.items) == 2  # finished tickets were saved immediately
    r2, _ = make_runner(tmp_path, [ok() for _ in range(4)])
    s2 = make_session(tmp_path, r2)
    s2.act_evaluation()
    assert r2.calls == 4  # only the 4 unfinished tickets were requested


def test_invalid_model_output_is_counted_not_invented(tmp_path: Path) -> None:
    r, _ = make_runner(tmp_path, [ok("not json")] * 2)
    res = r.structured_with_stats([], TicketPrediction, "t")
    assert res.value is None and res.calls == 2
