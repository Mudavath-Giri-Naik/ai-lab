"""Day 11: LLM API fundamentals, structured outputs and prompting in code.

Modes
-----
offline  Train and evaluate the TF-IDF + Logistic Regression baseline (no network).
models   List the Gemini models available to the key and verify two with minimal calls.
live     Run every Day 11 activity against the live Gemini API (resumable).

Design rules
------------
* The API key is read from the existing .env, held in memory and never printed/logged.
* Every API attempt is appended to api_calls.jsonl; every finished item is appended to
  items.jsonl and every finished activity is written atomically to live_activities.json,
  so a failure never destroys completed work and a re-run resumes where it stopped.
* Retries are bounded; rate limits are honoured; quota exhaustion stops the run cleanly.
* No result is ever invented: a ticket without a real model answer is reported as missing.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import random
import re
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
LABELS = ["Critical", "High", "Medium", "Low"]
TEMPLATE = json.loads((ROOT / "prompts/v1.json").read_text(encoding="utf-8"))
GEMINI_HOST = "generativelanguage.googleapis.com"
DEFAULT_BASE_URL = f"https://{GEMINI_HOST}/v1beta/openai/"
ACTIVITIES = ["temperature", "invoice", "tool", "validation", "prompts", "evaluation"]


# --------------------------------------------------------------------------- schemas
class TicketPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    priority: Literal["Critical", "High", "Medium", "Low"]
    reason: str = Field(min_length=1)


class ExtractedInvoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    invoice_id: str
    currency: Literal["USD", "EUR", "INR"]
    total: float = Field(ge=0)


# Fixed illustrative rates, not live financial information.
RATES = {"USD": 1.0, "EUR": 0.92, "INR": 83.0}


def get_exchange_rate(currency: str) -> dict[str, Any]:
    if currency not in RATES:
        raise ValueError("Unsupported currency")
    return {
        "currency": currency,
        "units_per_USD": RATES[currency],
        "source": "fixed exercise fixture; not a live rate",
    }


TOOL = {
    "type": "function",
    "function": {
        "name": "get_exchange_rate",
        "description": "Look up an illustrative USD conversion rate; not a current market rate.",
        "parameters": {
            "type": "object",
            "properties": {"currency": {"type": "string", "enum": list(RATES)}},
            "required": ["currency"],
        },
    },
}


# ------------------------------------------------------------------- data and baseline
def load_split(path: Path, test_ids: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path, dtype={"ticket_id": str})
    required = {"ticket_id", "title", "description", "priority"}
    if not required <= set(df.columns) or df[list(required)].isna().any().any():
        raise ValueError("Missing required columns or values")
    if df.ticket_id.duplicated().any() or not set(df.priority) <= set(LABELS):
        raise ValueError("Duplicate IDs or unknown priority")
    df["text"] = df.title.astype(str) + " " + df.description.astype(str)
    groups = df.title.str.lower().str.strip()
    if test_ids:
        old = pd.read_csv(test_ids, dtype={"ticket_id": str})
        if "ticket_id" not in old or old.ticket_id.duplicated().any() or not set(old.ticket_id) <= set(df.ticket_id):
            raise ValueError("Day 10 test IDs are invalid")
        test = df.set_index("ticket_id").loc[old.ticket_id].reset_index()
        train = df[~df.ticket_id.isin(old.ticket_id)].copy()
    else:
        a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(df.text, df.priority, groups))
        train, test = df.iloc[a].copy(), df.iloc[b].copy()
    assert not set(train.title.str.lower().str.strip()) & set(test.title.str.lower().str.strip())
    return train.reset_index(drop=True), test.reset_index(drop=True)


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict[str, Any], list[str]]:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced"),
    )
    model.fit(train.text, train.priority)
    start = time.perf_counter()
    pred: list[str] = []
    elapsed: list[float] = []
    for text in test.text:
        t = time.perf_counter()
        pred.append(model.predict([text])[0])
        elapsed.append(time.perf_counter() - t)
    critical = [p == "Critical" for a, p in zip(test.priority, pred, strict=True) if a == "Critical"]
    return {
        "method": "TF-IDF + Logistic Regression",
        "accuracy": accuracy_score(test.priority, pred),
        "macro_f1": f1_score(test.priority, pred, labels=LABELS, average="macro", zero_division=0),
        "critical_recall": sum(critical) / len(critical) if critical else None,
        "p95_ms": float(np.percentile(elapsed, 95) * 1000),
        "api_cost_per_1000_usd": 0.0,
        "coverage": 1.0,
        "n": len(test),
        "elapsed_seconds": time.perf_counter() - start,
    }, pred


class PromptBuilder:
    def __init__(self, train: pd.DataFrame) -> None:
        self.train = train
        self.vec = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform(train.text)

    def messages(self, text: str, few: bool = False) -> list[dict[str, str]]:
        examples = []
        if few:
            scores = (self.matrix @ self.vec.transform([text]).T).toarray().ravel()
            # Nearest training example per class; held-out labels are never used.
            for label in LABELS:
                ix = np.flatnonzero(self.train.priority.to_numpy() == label)
                if len(ix):
                    row = self.train.iloc[ix[np.argmax(scores[ix])]]
                    examples.append(
                        TEMPLATE["example_format"].format(text=html.escape(row.text), priority=row.priority)
                    )
        system = TEMPLATE["system"] + "\nTemplate version: " + TEMPLATE["version"]
        if examples:
            system += "\n<examples>\n" + "\n".join(examples) + "\n</examples>"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": TEMPLATE["context"].format(text=html.escape(text))},
        ]


def cost_usd(input_tokens: int, output_tokens: int, input_rate: float, output_rate: float) -> float:
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


# ------------------------------------------------------------------------- safety
_known_secrets: set[str] = set()
_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{8,}=*"),
    re.compile(r"(?i)([?&]key=)[^&\s\"']+"),
)


def register_secret(value: str | None) -> None:
    if value and len(value) >= 8:
        _known_secrets.add(value)


def sanitize(text: object, limit: int = 300) -> str:
    """Single-line, length-limited text with the key and key-shaped strings removed."""
    s = " ".join(str(text).split())
    for secret in _known_secrets:
        s = s.replace(secret, "***")
    for pattern in _SECRET_PATTERNS:
        s = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "***", s)
    return s[:limit]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, data: Any) -> None:
    """Atomic write: a crash mid-write can never leave a half-written results file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# -------------------------------------------------------------------- API error model
class ApiCallError(RuntimeError):
    """An API failure with the HTTP status, model name and a sanitized reason."""

    def __init__(
        self,
        status: int | None,
        model: str,
        reason: str,
        *,
        retryable: bool = False,
        fatal: bool = False,
        retry_after: float | None = None,
    ) -> None:
        self.status, self.model, self.reason = status, model, reason
        self.retryable, self.fatal, self.retry_after = retryable, fatal, retry_after
        super().__init__(f"HTTP {status if status is not None else 'n/a'} | model={model} | {reason}")


class BudgetExceeded(RuntimeError):
    """Hard request or cost cap reached; the run stops without further API use."""


RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
_TRANSPORT_ERRORS = {"APITimeoutError", "APIConnectionError", "ReadTimeout", "ConnectTimeout", "ConnectError", "TimeoutException"}


def classify_error(exc: Exception, model: str) -> ApiCallError:
    """Turn any SDK/transport exception into an ApiCallError (duck-typed, no secrets)."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, list) and body:
        body = body[0]
    err = body.get("error", body) if isinstance(body, dict) else {}
    err = err if isinstance(err, dict) else {}
    message = err.get("message") or getattr(exc, "message", None) or str(exc) or type(exc).__name__
    code = err.get("status")
    reason = sanitize(f"{code}: {message}" if code else message, 600)
    if status is None:
        return ApiCallError(None, model, f"{type(exc).__name__}: {reason}", retryable=type(exc).__name__ in _TRANSPORT_ERRORS)
    blob = json.dumps(body, default=str) if body is not None else str(exc)
    retry_after: float | None = None
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None and headers.get("retry-after"):
        try:
            retry_after = float(headers.get("retry-after"))
        except ValueError:
            retry_after = None
    if retry_after is None and (m := re.search(r'retryDelay"?:\s*"?([\d.]+)s|retry in ([\d.]+)s', blob)):
        retry_after = float(m.group(1) or m.group(2))
    quota_ids = re.findall(r'"quotaId":\s*"([^"]+)"', blob)
    if quota_ids:
        reason = sanitize(f"[quotaId={quota_ids[0]}] {reason}", 700)
    # Per-minute limits recover within a bounded wait; per-day or zero quotas do not.
    quota_fatal = status == 429 and bool(re.search(r"PerDay|limit: 0", blob))
    fatal = status in {401, 403} or quota_fatal
    return ApiCallError(
        status, model, reason,
        retryable=status in RETRYABLE_STATUS and not quota_fatal, fatal=fatal, retry_after=retry_after,
    )


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t)
    return t.strip()


@dataclass
class Structured:
    value: BaseModel | None
    raw: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class Runner:
    """Calls the chat-completions API with bounded retries, throttling and full logging."""

    def __init__(
        self,
        client: Any,
        model: str,
        rates: dict[str, tuple[float, float]],
        log_path: Path,
        max_calls: int,
        *,
        max_attempts: int = 3,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
        min_interval: float = 0.0,
        max_cost_usd: float | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int = 2048,
        sleep: Callable[[float], None] = time.sleep,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self.client, self.model, self.rates, self.log_path = client, model, rates, log_path
        self.max_calls, self.max_attempts = max_calls, max_attempts
        self.base_delay, self.max_delay, self.min_interval = base_delay, max_delay, min_interval
        self.max_cost_usd, self.reasoning_effort, self.max_tokens = max_cost_usd, reasoning_effort, max_tokens
        self.sleep, self.notify = sleep, notify or (lambda msg: print(msg, flush=True))
        self.calls = 0
        self.total_cost = 0.0
        self.logs: list[dict[str, Any]] = []
        self.last: dict[str, Any] = {}
        self._last_request = 0.0

    # -- request plumbing
    def _throttle(self) -> None:
        if self.min_interval > 0:
            wait = self._last_request + self.min_interval - time.monotonic()
            if wait > 0:
                self.sleep(wait)
        self._last_request = time.monotonic()

    def _check_budget(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExceeded("Request budget reached")
        if self.max_cost_usd is not None and self.total_cost >= self.max_cost_usd:
            raise BudgetExceeded(f"Cost cap reached (${self.total_cost:.4f} >= ${self.max_cost_usd:.2f})")

    def call(
        self,
        messages: list[dict[str, Any]],
        tag: str,
        temperature: float = 0,
        model: str | None = None,
        **extra: Any,
    ) -> Any:
        name = model or self.model
        if self.reasoning_effort and "reasoning_effort" not in extra:
            extra["reasoning_effort"] = self.reasoning_effort
        attempt = 0
        while True:
            attempt += 1
            self._check_budget()
            self._throttle()
            self.calls += 1
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=name, messages=messages, temperature=temperature, max_tokens=self.max_tokens, **extra
                )
                record = self._success(response, name, tag, attempt, started)
            except ApiCallError as err:  # unusable response (for example missing usage)
                self._record_failure(err, tag, attempt, started)
                raise
            except Exception as exc:  # noqa: BLE001 - classified, sanitized and re-raised below
                err = classify_error(exc, name)
                self._record_failure(err, tag, attempt, started)
                if err.retryable and not err.fatal and attempt < self.max_attempts:
                    self._backoff(err, attempt)
                    continue
                raise err from None
            self.last = record
            return response.choices[0].message

    def _success(self, response: Any, name: str, tag: str, attempt: int, started: float) -> dict[str, Any]:
        usage = response.usage
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        if prompt is None or completion is None:
            raise ApiCallError(200, name, "Provider did not return token usage")
        total = getattr(usage, "total_tokens", None)
        # Gemini reports thinking tokens only inside total_tokens, but bills them as output.
        thinking = max(0, int(total) - int(prompt) - int(completion)) if total is not None else 0
        billed_out = int(completion) + thinking
        in_rate, out_rate = self.rates[name]
        cost = cost_usd(int(prompt), billed_out, in_rate, out_rate)
        self.total_cost += cost
        record = {
            "ts": utc_now(), "tag": tag, "model": name, "attempt": attempt, "ok": True, "http_status": 200,
            "input_tokens": int(prompt), "output_tokens": billed_out, "reasoning_tokens": thinking,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3), "cost_usd": cost,
            "finish_reason": getattr(response.choices[0], "finish_reason", None),
        }
        self.record(record)
        return record

    def _record_failure(self, err: ApiCallError, tag: str, attempt: int, started: float) -> None:
        self.record({
            "ts": utc_now(), "tag": tag, "model": err.model, "attempt": attempt, "ok": False,
            "http_status": err.status, "reason": err.reason, "retryable": err.retryable,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        })

    def _backoff(self, err: ApiCallError, attempt: int) -> None:
        delay = err.retry_after if err.retry_after is not None else self.base_delay * 2 ** (attempt - 1)
        delay = min(self.max_delay, delay) * (1 + 0.1 * random.random())
        if err.status == 429:  # slow down for the rest of the run, not just this call
            self.min_interval = min(10.0, max(self.min_interval * 1.25, 1.0))
        self.notify(f"  ! {err} -> retry {attempt}/{self.max_attempts - 1} in {delay:.1f}s")
        self.sleep(delay)

    def record(self, rec: dict[str, Any]) -> None:
        self.logs.append(rec)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # -- structured output
    def structured_with_stats(
        self, messages: list[dict[str, Any]], schema: type[BaseModel], tag: str, model: str | None = None
    ) -> Structured:
        fmt = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        msgs = list(messages)
        result = Structured(value=None)
        for _ in range(2):  # one validation retry, then give up honestly
            message = self.call(msgs, tag, model=model, response_format=fmt)
            result.calls += 1
            result.latency_ms += self.last.get("latency_ms", 0.0)
            result.cost_usd += self.last.get("cost_usd", 0.0)
            result.input_tokens += self.last.get("input_tokens", 0)
            result.output_tokens += self.last.get("output_tokens", 0)
            result.raw = message.content or ""
            try:
                result.value = schema.model_validate_json(_strip_fence(result.raw))
                return result
            except ValidationError:
                msgs = msgs + [
                    {"role": "assistant", "content": result.raw},
                    {"role": "user", "content": "Validation failed. Return only JSON matching the requested schema, including all required fields and valid values."},
                ]
        return result

    def structured(self, messages: list[dict[str, Any]], schema: type[BaseModel], tag: str, model: str | None = None) -> BaseModel | None:
        return self.structured_with_stats(messages, schema, tag, model).value

    # -- function calling
    def exchange_roundtrip(self) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "Use the supplied tool. Clearly describe the rate as a fixed exercise fixture."},
            {"role": "user", "content": "How many INR does 1 USD equal in the exercise fixture?"},
        ]
        first = self.call(messages, "tool_request", tools=[TOOL], tool_choice={"type": "function", "function": {"name": "get_exchange_rate"}})
        request = dict(self.last)
        calls = first.tool_calls or []
        if len(calls) != 1 or calls[0].function.name != "get_exchange_rate":
            raise RuntimeError("Expected one approved exchange-rate tool call")
        c = calls[0]
        args = json.loads(c.function.arguments)
        result = get_exchange_rate(**args)
        # Return the whole tool_call object: Gemini 3 attaches a thought_signature that must be echoed back.
        messages.append({"role": "assistant", "content": first.content or "", "tool_calls": [c.model_dump(exclude_none=True)]})
        messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})
        final = self.call(messages, "tool_result", tools=[TOOL], tool_choice="none")
        return {
            "arguments": args, "tool_result": result, "final_text": final.content,
            "asked_for_inr": args.get("currency") == "INR",
            "latency_ms": round(request["latency_ms"] + self.last["latency_ms"], 3),
            "cost_usd": request["cost_usd"] + self.last["cost_usd"],
        }


# ------------------------------------------------------------------ persistence
class ItemStore:
    """Append-only record of every finished item; the basis for resumable execution."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.items: dict[str, dict[str, Any]] = {}
        self.skipped_lines = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.items[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    self.skipped_lines += 1  # e.g. a line cut off by a crash

    def get(self, key: str) -> dict[str, Any] | None:
        return self.items.get(key)

    def put(self, key: str, data: dict[str, Any]) -> dict[str, Any]:
        rec = {"key": key, "ts": utc_now(), **data}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.items[key] = rec
        return rec


# ------------------------------------------------------------------------ metrics
def run_metrics(actual: list[str], predicted: list[str], latencies: list[float], costs: list[float], in_tok: int, out_tok: int) -> dict[str, Any]:
    n = len(actual)
    crit = [p == "Critical" for a, p in zip(actual, predicted, strict=True) if a == "Critical"]
    return {
        "n": n,
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0),
        "critical_recall": sum(crit) / len(crit) if crit else None,
        "p95_ms": float(np.percentile(latencies, 95)),
        "mean_ms": float(np.mean(latencies)),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_cost_usd": sum(costs),
        "api_cost_per_1000_usd": sum(costs) * 1000 / n,
        "coverage": sum(p in LABELS for p in predicted) / n,
    }


def estimate_run(builder: PromptBuilder, test: pd.DataFrame, rates: tuple[float, float], repeats: int, out_tokens_per_call: float) -> dict[str, Any]:
    """Pre-flight estimate. Input tokens ~ characters / 4 (approximation, no tokenizer available)."""
    chars = {v: sum(len(json.dumps(builder.messages(t, v == "few-shot"))) for t in test.text) for v in ("zero-shot", "few-shot")}
    calls = len(test) * 2 * repeats
    in_tok = sum(c / 4 for c in chars.values()) * repeats
    out_tok = calls * out_tokens_per_call
    return {"nominal_calls": calls, "est_input_tokens": int(in_tok), "est_output_tokens": int(out_tok),
            "est_cost_usd": cost_usd(int(in_tok), int(out_tok), *rates)}


# ----------------------------------------------------------------- offline mode
def offline(path: Path, test_ids: Path | None = None, out: Path = OUT, quiet: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    out.mkdir(parents=True, exist_ok=True)
    train, test = load_split(path, test_ids)
    b, pred = baseline(train, test)
    test[["ticket_id", "priority"]].to_csv(out / "test_ids.csv", index=False)
    write_json(out / "baseline.json", b)
    if not quiet:
        print("Dataset:", path.name, "SHA256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
        print("Train:", len(train), "Test:", len(test), "Title overlap: 0")
        print("Split:", "original test IDs" if test_ids else "reconstructed grouped split, seed 42")
        print("Baseline accuracy:", f"{b['accuracy']:.4%}", "Macro F1:", f"{b['macro_f1']:.4f}")
        print("Local prediction p95:", f"{b['p95_ms']:.3f} ms", "External API cost: $0 (compute excluded)")
        print(classification_report(test.priority, pred, labels=LABELS, zero_division=0))
        print("Live LLM measurements: NOT RUN in offline mode")
    return train, test, b, pred


# ------------------------------------------------------------ key, pricing, models
def load_key() -> str:
    """Read the Gemini key from the existing .env (or environment) without echoing it."""
    values = dotenv_values(ROOT.parent / ".env")
    key = values.get("GEMINI_API_KEY") or values.get("API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY")
    if not key or key == "replace-me":
        raise SystemExit("No Gemini key found: set GEMINI_API_KEY in the existing E:\\ai-lab\\.env (never commit it).")
    register_secret(key)
    return key


def resolve_base_url() -> str:
    url = dotenv_values(ROOT.parent / ".env").get("BASE_URL") or os.getenv("BASE_URL") or DEFAULT_BASE_URL
    parsed = httpx.URL(url)
    if parsed.scheme != "https" or parsed.host != GEMINI_HOST:
        raise SystemExit(f"Refusing to send the Gemini key to host '{parsed.host}'. BASE_URL must be https://{GEMINI_HOST}/...")
    return url if url.endswith("/") else url + "/"


def load_pricing(path: Path = ROOT / "pricing.json") -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def list_available_models(key: str) -> list[dict[str, Any]]:
    """Google's model listing API (models.list); the key travels in a header, never in the URL."""
    models: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        params: dict[str, Any] = {"pageSize": 100}
        if token:
            params["pageToken"] = token
        r = httpx.get(f"https://{GEMINI_HOST}/v1beta/models", headers={"x-goog-api-key": key}, params=params, timeout=30)
        if r.status_code != 200:
            raise ApiCallError(r.status_code, "models.list", sanitize(r.text))
        data = r.json()
        models += data.get("models", [])
        token = data.get("nextPageToken")
        if not token:
            return models


def make_client(key: str, base_url: str) -> Any:
    from openai import OpenAI

    # Timeout above the slowest observed response; SDK retries off so only our bounded retries apply.
    return OpenAI(api_key=key, base_url=base_url, timeout=120, max_retries=0)


def probe_model(runner: Runner, model: str) -> dict[str, Any]:
    """Minimal real request: succeeds only if the model answers on the chat endpoint with text."""
    try:
        msg = runner.call([{"role": "user", "content": "Reply with the single word: ok"}], "probe", model=model)
        text = (msg.content or "").strip()
        last = runner.last
        return {"model": model, "ok": bool(text), "http_status": 200, "reply": sanitize(text, 40),
                "latency_ms": last["latency_ms"], "input_tokens": last["input_tokens"], "output_tokens": last["output_tokens"],
                "reason": None if text else "empty reply"}
    except ApiCallError as err:
        return {"model": model, "ok": False, "http_status": err.status, "reason": err.reason}


def select_models(args: argparse.Namespace) -> None:
    key = load_key()
    base = resolve_base_url()
    pricing = load_pricing()
    listed = list_available_models(key)
    usable = sorted(m["name"].removeprefix("models/") for m in listed if "generateContent" in m.get("supportedGenerationMethods", []))
    print(f"models.list: {len(listed)} models, {len(usable)} support generateContent")
    out = Path(args.out_dir or OUT)
    runner = Runner(make_client(key, base), "n/a", {m: (v["input"], v["output"]) for m, v in pricing["models"].items()},
                    out / "api_calls.jsonl", 40, max_attempts=3, max_cost_usd=0.05)
    probes: list[dict[str, Any]] = []
    selected: list[str] = []
    for model in [*pricing["preferred_order"], *args.also]:
        listed_ok = model in usable
        if len(selected) >= 2 and model not in args.also:
            probes.append({"model": model, "ok": None, "reason": "not probed (two models already verified)", "listed": listed_ok})
            continue
        if model not in runner.rates:
            runner.rates[model] = (0.0, 0.0)  # diagnostic probe only; never used for cost figures
        probe = probe_model(runner, model)
        probe["listed"] = listed_ok
        probes.append(probe)
        verdict = "OK" if probe["ok"] else f"FAIL (HTTP {probe['http_status']}: {probe['reason']})"
        print(f"  probe {model:26} {verdict}")
        if probe["ok"] and model in pricing["preferred_order"] and model not in selected:
            selected.append(model)
    if len(selected) < 2:
        raise SystemExit(f"Only {len(selected)} verified model(s); see {out / 'model_selection.json'}. Retry later or pass --also.")
    write_json(out / "model_selection.json", {
        "checked_at": utc_now(), "list_api": f"GET https://{GEMINI_HOST}/v1beta/models",
        "generateContent_models": usable, "probes": probes,
        "selected": {"primary": selected[0], "second": selected[1]},
        "rates_usd_per_million": {m: pricing["models"][m] for m in selected},
        "pricing_source": pricing["source"], "pricing_retrieved": pricing["retrieved"],
    })
    print(f"Selected: primary={selected[0]} second={selected[1]} -> {out / 'model_selection.json'}")


# ------------------------------------------------------------------- live session
@dataclass
class Session:
    runner: Runner
    store: ItemStore
    builder: PromptBuilder
    test: pd.DataFrame
    baseline: dict[str, Any]
    baseline_pred: list[str]
    out: Path
    model: str
    second: str
    repeats: int
    temperature: float
    meta: dict[str, Any]
    results: dict[str, Any] = field(default_factory=dict)
    max_consecutive_failures: int = 5

    # -- bookkeeping
    def save(self) -> None:
        self.results["meta"] = {**self.meta, "updated_at": utc_now()}
        write_json(self.out / "live_activities.json", self.results)

    def item(self, key: str, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        cached = self.store.get(key)
        if cached is not None:
            return cached
        return self.store.put(key, compute())

    # -- activities
    def act_temperature(self) -> list[dict[str, Any]]:
        msgs = [{"role": "system", "content": "Answer in one short sentence."},
                {"role": "user", "content": "Explain why validation matters in AI applications."}]
        rows = []
        for model in (self.model, self.second):
            for temp in (0, 1):
                def go(model: str = model, temp: int = temp) -> dict[str, Any]:
                    message = self.runner.call(msgs, "temperature", temperature=temp, model=model)
                    last = self.runner.last
                    return {"model": model, "temperature": temp, "text": (message.content or "").strip(),
                            **{k: last[k] for k in ("input_tokens", "output_tokens", "reasoning_tokens", "latency_ms", "cost_usd")}}
                rec = self.item(f"temperature|{model}|{temp}", go)
                print(f"  {model} t={temp}: {sanitize(rec['text'], 90)}")
                rows.append({k: v for k, v in rec.items() if k not in ("key", "ts")})
        return rows

    def act_invoice(self) -> dict[str, Any]:
        def go() -> dict[str, Any]:
            res = self.runner.structured_with_stats(
                [{"role": "system", "content": "Extract invoice fields."}, {"role": "user", "content": "Invoice INV-101, total 125.50 USD."}],
                ExtractedInvoice, "invoice")
            return {"valid": res.value is not None, "extracted": res.value.model_dump() if res.value else None, "raw": res.raw,
                    "calls": res.calls, "latency_ms": res.latency_ms, "cost_usd": res.cost_usd}
        rec = self.item(f"invoice|{self.model}", go)
        print("  invoice:", rec["extracted"])
        return {k: v for k, v in rec.items() if k not in ("key", "ts")}

    def act_tool(self) -> dict[str, Any]:
        rec = self.item(f"tool|{self.model}", self.runner.exchange_roundtrip)
        print("  tool args:", rec["arguments"], "->", rec["tool_result"]["units_per_USD"])
        return {k: v for k, v in rec.items() if k not in ("key", "ts")}

    def _classify(self, key: str, text: str, few: bool, tag: str) -> dict[str, Any]:
        def go() -> dict[str, Any]:
            res = self.runner.structured_with_stats(self.builder.messages(text, few), TicketPrediction, tag)
            return {"valid": res.value is not None, "prediction": res.value.model_dump() if res.value else None,
                    "calls": res.calls, "latency_ms": round(res.latency_ms, 3), "cost_usd": res.cost_usd,
                    "input_tokens": res.input_tokens, "output_tokens": res.output_tokens}
        return self.item(key, go)

    def act_validation(self) -> dict[str, Any]:
        samples = []
        subset = self.test.head(20)
        for i, row in enumerate(subset.itertuples(), 1):
            rec = self._classify(f"validation20|{self.model}|{row.ticket_id}", row.text, False, "validation20")
            samples.append({"ticket_id": row.ticket_id, "valid": rec["valid"], "prediction": rec["prediction"], "latency_ms": rec["latency_ms"], "cost_usd": rec["cost_usd"]})
            print(f"  validation {i}/{len(subset)} {row.ticket_id} valid={rec['valid']}", flush=True)
        self.results["valid_fraction"] = sum(x["valid"] for x in samples) / len(samples)
        return samples

    def act_prompts(self) -> list[dict[str, Any]]:
        out = []
        for row in self.test.head(5).itertuples():
            for few in (False, True):
                variant = "few-shot" if few else "zero-shot"
                rec = self._classify(f"prompt5|{self.model}|{variant}|{row.ticket_id}", row.text, few, "prompt5")
                out.append({"ticket_id": row.ticket_id, "variant": variant, "actual": row.priority, "output": rec["prediction"],
                            "latency_ms": rec["latency_ms"], "cost_usd": rec["cost_usd"]})
                shown = (rec["prediction"] or {}).get("priority", "INVALID")
                print(f"  prompts {row.ticket_id} {variant:9} -> {shown} (actual {row.priority})", flush=True)
        return out

    def act_evaluation(self) -> dict[str, Any]:
        n = len(self.test)
        runs: dict[str, dict[str, Any]] = {}
        incomplete: list[dict[str, Any]] = []
        total_steps = n * 2 * self.repeats
        step = 0
        started = time.monotonic()
        for rep in range(1, self.repeats + 1):
            for few in (False, True):
                variant = "few-shot" if few else "zero-shot"
                run_id = f"{variant}-{rep}"
                actual: list[str] = []
                predicted: list[str] = []
                lat: list[float] = []
                cost: list[float] = []
                in_tok = out_tok = missing = streak = 0
                for row in self.test.itertuples():
                    step += 1
                    key = f"eval|{self.model}|{variant}|{rep}|{row.ticket_id}"
                    cached = self.store.get(key) is not None
                    try:
                        rec = self._classify(key, row.text, few, run_id)
                        streak = 0
                    except ApiCallError as err:
                        if err.fatal:
                            raise
                        missing += 1
                        streak += 1
                        print(f"  [{step}/{total_steps}] {run_id} {row.ticket_id}: NOT SCORED ({err})", flush=True)
                        if streak >= self.max_consecutive_failures:
                            raise
                        continue
                    label = (rec["prediction"] or {}).get("priority", "INVALID")
                    actual.append(row.priority)
                    predicted.append(label)
                    lat.append(rec["latency_ms"])
                    cost.append(rec["cost_usd"])
                    in_tok += rec["input_tokens"]
                    out_tok += rec["output_tokens"]
                    if not cached and (step % 10 == 0 or step == total_steps):
                        done_live = max(1, step)
                        eta = (time.monotonic() - started) / done_live * (total_steps - step) / 60
                        print(f"  [{step}/{total_steps}] {run_id} {row.ticket_id} -> {label} (actual {row.priority}) "
                              f"{rec['latency_ms'] / 1000:.1f}s | spent ${self.runner.total_cost:.4f} | ~{eta:.0f} min left", flush=True)
                if missing:
                    incomplete.append({"run_id": run_id, "scored": len(actual), "missing": missing, "total": n})
                    continue
                runs[run_id] = {"method": variant, "repeat": rep, "model": self.model, **run_metrics(actual, predicted, lat, cost, in_tok, out_tok)}
                self.write_comparison(runs, incomplete)
                m = runs[run_id]
                print(f"  == {run_id}: accuracy {m['accuracy']:.2%} macro-F1 {m['macro_f1']:.4f} p95 {m['p95_ms']:.0f} ms "
                      f"cost ${m['total_cost_usd']:.4f}", flush=True)
        self.write_comparison(runs, incomplete)
        self.write_predictions()
        if incomplete:
            raise RuntimeError(f"{len(incomplete)} run(s) incomplete; re-run the same command to retry only the missing tickets")
        return {"runs": len(runs)}

    def write_comparison(self, runs: dict[str, dict[str, Any]], incomplete: list[dict[str, Any]]) -> None:
        summary: dict[str, Any] = {}
        for variant in ("zero-shot", "few-shot"):
            vr = [r for r in runs.values() if r["method"] == variant]
            if vr:
                summary[variant] = {
                    "runs": len(vr),
                    **{f"mean_{k}": float(np.mean([r[k] for r in vr])) for k in ("accuracy", "macro_f1", "p95_ms", "api_cost_per_1000_usd")},
                    "total_cost_usd": float(sum(r["total_cost_usd"] for r in vr)),
                }
        expected = self.repeats * 2
        write_json(self.out / "comparison.json", {
            "generated_at": utc_now(),
            "status": "complete" if len(runs) == expected and not incomplete else "partial",
            "full_test_set": self.meta["full_test_set"], "test_count": len(self.test),
            "same_tickets_for_all_methods": True, "classifier_model": self.model, "temperature": self.temperature,
            "split_source": self.meta["split_source"], "baseline": self.baseline,
            "llm_runs": sorted(runs.values(), key=lambda r: (r["repeat"], r["method"] != "zero-shot")),
            "llm_summary": summary, "incomplete_runs": incomplete,
            "notes": "p95 latency is end-to-end per ticket including the validation retry; backoff/throttle waits are excluded. "
                     "Cost is an estimate from token usage and published rates; thinking tokens are billed as output.",
        })

    def write_predictions(self) -> None:
        rows = []
        for key, rec in self.store.items.items():
            parts = key.split("|")
            if parts[0] == "eval" and parts[1] == self.model:
                actual = self.test.loc[self.test.ticket_id == parts[4], "priority"]
                if len(actual):
                    rows.append({"ticket_id": parts[4], "run": int(parts[3]), "variant": parts[2], "actual": actual.iloc[0],
                                 "predicted": (rec["prediction"] or {}).get("priority", "INVALID"), "latency_ms": rec["latency_ms"]})
        if rows:
            pd.DataFrame(rows).sort_values(["variant", "run", "ticket_id"]).to_csv(self.out / "llm_predictions.csv", index=False)


def run_activity(s: Session, name: str, fn: Callable[[], Any], store_as: str, force: bool) -> bool:
    """Run one activity; persist the result immediately; a failure never erases earlier results."""
    status = s.results.setdefault("activity_status", {})
    if status.get(name, {}).get("state") == "complete" and not force:
        print(f"[skip] {name}: already complete")
        return True
    print(f"[run ] {name}", flush=True)
    t0 = time.monotonic()
    try:
        result = fn()
    except (ApiCallError, BudgetExceeded, RuntimeError) as err:
        status[name] = {"state": "failed", "error": sanitize(err, 500), "http_status": getattr(err, "status", None),
                        "model": getattr(err, "model", None), "at": utc_now()}
        s.save()
        print(f"[FAIL] {name}: {sanitize(err, 500)}", flush=True)
        if isinstance(err, BudgetExceeded) or getattr(err, "fatal", False):
            raise
        return False
    if store_as:
        s.results[store_as] = result
    status[name] = {"state": "complete", "seconds": round(time.monotonic() - t0, 1), "at": utc_now()}
    s.save()
    print(f"[ ok ] {name} saved ({time.monotonic() - t0:.0f}s)", flush=True)
    return True


def archive_outputs(out: Path) -> None:
    names = ("live_activities.json", "comparison.json", "api_calls.jsonl", "items.jsonl", "llm_predictions.csv")
    present = [out / n for n in names if (out / n).exists()]
    if present:
        dest = out / "archive" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        for p in present:
            shutil.move(str(p), dest / p.name)
        print(f"Archived previous results to {dest}")


def live(args: argparse.Namespace) -> int:
    key = load_key()
    base = resolve_base_url()
    pricing = load_pricing()
    out = Path(args.out_dir) if args.out_dir else (OUT / "smoke" if args.smoke else OUT)
    limit = 5 if args.smoke and not args.limit else args.limit
    repeats = 1 if args.smoke and args.repeats is None else (args.repeats or 2)
    sel_path = OUT / "model_selection.json"
    if args.model and args.second_model:
        model, second = args.model, args.second_model
    elif sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))["selected"]
        model, second = args.model or sel["primary"], args.second_model or sel["second"]
    else:
        raise SystemExit("No verified models yet. Run: uv run python day11/day11.py models")
    if model == second:
        raise SystemExit("Use two different supported models.")
    rates: dict[str, tuple[float, float]] = {}
    for name, ir, orr in ((model, args.input_rate, args.output_rate), (second, args.second_input_rate, args.second_output_rate)):
        known = pricing["models"].get(name)
        pair = (ir if ir is not None else (known or {}).get("input"), orr if orr is not None else (known or {}).get("output"))
        if pair[0] is None or pair[1] is None or pair[0] < 0 or pair[1] < 0:
            raise SystemExit(f"No price for {name}: add it to pricing.json or pass --input-rate/--output-rate (USD per 1M tokens).")
        rates[name] = (float(pair[0]), float(pair[1]))

    train, test, base_metrics, base_pred = offline(args.tickets, args.day10_test_ids, quiet=True)
    full = limit is None
    if limit:
        test = test.head(limit).copy()
    if limit:  # score the baseline on exactly the tickets the LLM sees, never the larger split
        sub_pred = base_pred[:limit]
        sub = run_metrics(list(test.priority), sub_pred, [base_metrics["p95_ms"]], [0.0], 0, 0)
        base_metrics = {**base_metrics, "accuracy": sub["accuracy"], "macro_f1": sub["macro_f1"],
                        "critical_recall": sub["critical_recall"], "n": limit,
                        "scope": f"first {limit} held-out tickets (full-split p95 latency)"}
    builder = PromptBuilder(train)
    items_path = out / "items.jsonl"
    store = ItemStore(items_path)
    measured = [r["output_tokens"] for r in store.items.values() if str(r["key"]).startswith("eval|") and "output_tokens" in r]
    est = estimate_run(builder, test, rates[model], repeats, float(np.mean(measured)) if measured else 150.0)
    print(f"Mode: {'FULL' if full else f'PARTIAL smoke ({limit} tickets)'} | models: {model} (primary), {second}")
    print(f"Pre-flight estimate for the ticket evaluation: ~{est['nominal_calls']} calls, ~{est['est_input_tokens']:,} input / "
          f"~{est['est_output_tokens']:,} output tokens, ~${est['est_cost_usd']:.3f} at paid rates "
          f"(${rates[model][0]}/${rates[model][1]} per 1M). Data sent to Google: ticket text from {len(test)} held-out tickets "
          "+ 4 similar training tickets per few-shot request (training labels only).")
    print("Quota: Google exposes no quota API; remaining quota is only visible via HTTP 429 responses (handled below).")
    if args.dry_run:
        print("Dry run: no API request was made.")
        return 0
    if not args.authorize:
        raise SystemExit("Live mode sends ticket text to Google and may consume paid quota. Re-run with --authorize once approved.")
    if est["est_cost_usd"] > args.max_cost_usd:
        raise SystemExit(f"Estimated ${est['est_cost_usd']:.2f} exceeds --max-cost-usd {args.max_cost_usd}. Raise the cap only with approval.")
    if args.fresh:
        archive_outputs(out)
        store = ItemStore(items_path)

    fingerprint = {"models": [model, second], "limit": limit, "repeats": repeats, "temperature": args.temperature,
                   "reasoning_effort": args.reasoning_effort, "template": TEMPLATE["version"],
                   "dataset_sha256": hashlib.sha256(args.tickets.read_bytes()).hexdigest()}
    results: dict[str, Any] = {}
    results_path = out / "live_activities.json"
    if results_path.exists():
        try:
            results = json.loads(results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            results_path.replace(results_path.with_suffix(".corrupt.json"))
            results = {}
        old = results.get("meta", {}).get("fingerprint")
        if results and old != fingerprint:
            raise SystemExit("Existing results were produced with different settings; re-run with --fresh to archive them first.")
    meta = {"fingerprint": fingerprint, "models": [model, second], "primary_model": model, "rates_usd_per_million": rates,
            "pricing_source": pricing["source"], "pricing_retrieved": pricing["retrieved"], "full_test_set": full, "test_count": len(test),
            "repeats": repeats, "temperature": args.temperature, "reasoning_effort": args.reasoning_effort,
            "split_source": "original test IDs" if args.day10_test_ids else "reconstructed grouped split, seed 42",
            "dataset_sha256": fingerprint["dataset_sha256"], "api_host": GEMINI_HOST}
    runner = Runner(make_client(key, base), model, rates, out / "api_calls.jsonl", args.max_calls, max_attempts=args.max_attempts,
                    min_interval=60.0 / args.rpm if args.rpm > 0 else 0.0, max_cost_usd=args.max_cost_usd, reasoning_effort=args.reasoning_effort)
    session = Session(runner, store, builder, test, base_metrics, base_pred, out, model, second, repeats, args.temperature, meta, results)

    print("Pre-flight: verifying both models with one minimal request each")
    for m in (model, second):
        probe = probe_model(runner, m)
        if not probe["ok"]:
            raise SystemExit(f"Model check failed: HTTP {probe['http_status']} model={m}: {probe['reason']}")
        print(f"  {m}: OK ({probe['latency_ms']:.0f} ms)")
    session.save()

    plan: list[tuple[str, Callable[[], Any], str]] = [
        ("temperature", session.act_temperature, "temperature_comparison"), ("invoice", session.act_invoice, "invoice"),
        ("tool", session.act_tool, "tool"), ("validation", session.act_validation, "validation20"),
        ("prompts", session.act_prompts, "prompt_tests"), ("evaluation", session.act_evaluation, ""),
    ]
    selected = args.activities or ACTIVITIES
    failed: list[str] = []
    try:
        for name, fn, dest in plan:
            if name in selected and not run_activity(session, name, fn, dest, args.force):
                failed.append(name)
    except (ApiCallError, BudgetExceeded) as err:
        failed.append("(run aborted)")
        print(f"ABORTED: {sanitize(err, 500)}\nCompleted work is saved; re-run the same command to resume.")
    print(f"API attempts this session: {runner.calls} | est. cost this session: ${runner.total_cost:.4f}")
    done = [n for n, st in session.results.get("activity_status", {}).items() if st["state"] == "complete"]
    print("Completed activities:", ", ".join(done) or "none")
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["offline", "models", "live"])
    p.add_argument("--tickets", type=Path, default=ROOT / "tickets_labelled.csv")
    p.add_argument("--day10-test-ids", type=Path)
    p.add_argument("--authorize", action="store_true", help="approve sending ticket text to Google and using API quota")
    p.add_argument("--dry-run", action="store_true", help="print the plan and cost estimate without any API request")
    p.add_argument("--smoke", action="store_true", help="5 tickets, 1 repeat, results in outputs/smoke")
    p.add_argument("--model")
    p.add_argument("--second-model")
    p.add_argument("--also", nargs="*", default=[], help="extra model names to probe in 'models' mode")
    p.add_argument("--input-rate", type=float)
    p.add_argument("--output-rate", type=float)
    p.add_argument("--second-input-rate", type=float)
    p.add_argument("--second-output-rate", type=float)
    p.add_argument("--repeats", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--reasoning-effort", default="low", choices=["minimal", "low", "medium", "high"])
    p.add_argument("--max-calls", type=int, default=1700, help="hard cap on HTTP attempts")
    p.add_argument("--max-attempts", type=int, default=3, help="attempts per request incl. the first (bounded retries)")
    p.add_argument("--max-cost-usd", type=float, default=1.0, help="stop if the estimated spend reaches this")
    p.add_argument("--rpm", type=float, default=14.0, help="requests per minute pacing (free tier allows 15 per model)")
    p.add_argument("--activities", nargs="*", choices=ACTIVITIES)
    p.add_argument("--force", action="store_true", help="re-run activities already marked complete")
    p.add_argument("--fresh", action="store_true", help="archive previous results and start over")
    p.add_argument("--out-dir")
    args = p.parse_args(argv)
    if (args.repeats is not None and args.repeats < 1) or args.max_calls < 1 or args.max_attempts < 1 or (args.limit is not None and args.limit < 1):
        p.error("Counts must be positive")
    try:
        if args.mode == "offline":
            offline(args.tickets, args.day10_test_ids)
            return 0
        if args.mode == "models":
            select_models(args)
            return 0
        return live(args)
    except (ApiCallError, BudgetExceeded) as err:
        print(f"ERROR: {sanitize(err, 500)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
