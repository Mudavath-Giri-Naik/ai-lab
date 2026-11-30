"""Day 13: evaluate Gemini-generated RAG answers for baseline vs improved retrieval.

Baseline : fixed 500-char chunks, TF-IDF vector top-3.
Improved : recursive chunks, hybrid (TF-IDF + BM25, RRF) top-10 -> cross-encoder rerank -> top-3.

Each (pipeline, question) prompt is sent to Gemini at most once; responses are cached on disk keyed
by a hash of model+prompt, so re-runs make no repeat API calls. The API key is read from .env and is
never printed or written. Retries are bounded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "gemini"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"  # priced + verified available in Day 11
MAX_ATTEMPTS = 3
TOP_K = 3

SYSTEM = (
    "You answer employee policy questions using ONLY the numbered context passages. "
    "If the context does not contain the answer, set answer to \"I don't know.\" and citation to null. "
    'Reply as JSON: {"answer": "<one or two sentences>", "citation": "<passage id or null>"}.'
)


class Reply(BaseModel):
    answer: str
    citation: str | None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Generation(BaseModel):
    reply: Reply | None
    usage: Usage
    latency_ms: float
    error: str | None = None


class Graded(BaseModel):
    pipeline: str
    question: str
    expected: str | None
    source: str | None
    answer: str
    citation: str | None
    phrase_ok: bool
    citation_ok: bool
    refused: bool
    correct: bool
    retrieval_ms: float
    generation_ms: float
    cached: bool
    prompt_key: str
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None


class ChatClient(Protocol):
    def complete(self, model: str, system: str, user: str) -> tuple[str, Usage]: ...


class GeminiClient:
    """Thin wrapper over the OpenAI-compatible Gemini endpoint. Key never leaves this object."""

    def __init__(self, api_key: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL, timeout=60, max_retries=0)

    def complete(self, model: str, system: str, user: str) -> tuple[str, Usage]:
        r = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        u = r.usage
        usage = Usage(
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
        )
        return r.choices[0].message.content or "", usage


def build_prompt(question: str, passages: list[tuple[str, str]]) -> str:
    ctx = "\n".join(f"[{pid}] {text.strip()}" for pid, text in passages)
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def parse_reply(raw: str) -> Reply:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return Reply.model_validate(json.loads(text))


def generate(client: ChatClient, model: str, prompt: str, sleep: float = 2.0) -> Generation:
    """One bounded-retry call. Retries only transport/server errors, never bad JSON."""
    last = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t = time.perf_counter()
        try:
            raw, usage = client.complete(model, SYSTEM, prompt)
        except Exception as exc:  # noqa: BLE001 - message only; never include request headers/key
            last = f"{type(exc).__name__}: {str(exc)[:200]}"
            if attempt < MAX_ATTEMPTS:
                time.sleep(sleep * 2**attempt)
            continue
        ms = (time.perf_counter() - t) * 1000
        try:
            return Generation(reply=parse_reply(raw), usage=usage, latency_ms=ms)
        except (json.JSONDecodeError, ValidationError) as exc:
            return Generation(reply=None, usage=usage, latency_ms=ms, error=f"bad_json: {type(exc).__name__}")
    return Generation(reply=None, usage=Usage(), latency_ms=0.0, error=last or "failed")


def grade(question: str, source: str | None, expected: str | None, relevant: list[str], reply: Reply | None) -> tuple[bool, bool, bool, bool]:
    """Return (phrase_ok, citation_ok, refused, correct). Strict, deterministic."""
    if reply is None:
        return False, False, False, False
    refused = "don't know" in reply.answer.lower() or "do not know" in reply.answer.lower()
    if source is None:
        ok = refused and not reply.citation
        return ok, ok, refused, ok
    phrase_ok = (expected or "").lower() in reply.answer.lower()
    citation_ok = reply.citation in relevant
    return phrase_ok, citation_ok, refused, phrase_ok and citation_ok and not refused


def cost_usd(usage: Usage, rates: dict[str, float]) -> float:
    return (usage.prompt_tokens * rates["input"] + usage.completion_tokens * rates["output"]) / 1_000_000


def load_key() -> str:
    from dotenv import load_dotenv

    load_dotenv(ROOT.parent / ".env")
    key = os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in E:\\ai-lab\\.env")
    return key


def load_cache(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run(client: ChatClient, model: str, rates: dict[str, float], limit: int | None, out: Path) -> dict[str, Any]:
    from evaluate import LABELS, Index, chunks

    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "cache.json"
    cache = load_cache(cache_path)

    from sentence_transformers import CrossEncoder

    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pipelines = {
        "baseline_fixed_vector": (Index(chunks("fixed")), "vector", None),
        "improved_hybrid_rerank": (Index(chunks("recursive")), "rerank", ce),
    }
    graded: list[Graded] = []
    api_calls = 0
    for name, (index, mode, encoder) in pipelines.items():
        for question, source, expected in LABELS[:limit]:
            t = time.perf_counter()
            top = [(i, txt) for i, txt, _ in index.rank(question, mode, encoder)[:TOP_K]]
            retrieval_ms = (time.perf_counter() - t) * 1000
            prompt = build_prompt(question, top)
            key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()
            cached = key in cache
            if cached:
                gen = Generation.model_validate(cache[key])
            else:
                gen = generate(client, model, prompt)
                api_calls += 1
                if gen.error is None:  # never cache failures
                    cache[key] = gen.model_dump()
                    cache_path.write_text(json.dumps(cache), encoding="utf-8")
            relevant = [i for i, txt in index.docs if source and i.startswith(source + ":") and (expected or "").lower() in txt.lower()]
            phrase_ok, citation_ok, refused, correct = grade(question, source, expected, relevant, gen.reply)
            graded.append(
                Graded(
                    pipeline=name, question=question, expected=expected, source=source,
                    answer=gen.reply.answer if gen.reply else "", citation=gen.reply.citation if gen.reply else None,
                    phrase_ok=phrase_ok, citation_ok=citation_ok, refused=refused, correct=correct,
                    retrieval_ms=retrieval_ms, generation_ms=gen.latency_ms, cached=cached, prompt_key=key,
                    prompt_tokens=gen.usage.prompt_tokens, completion_tokens=gen.usage.completion_tokens, error=gen.error,
                )
            )
            if not cached:
                time.sleep(1.0)  # gentle pacing for rate limits
    summary: dict[str, Any] = {"model": model, "rates_usd_per_1M": rates, "api_calls_made_this_run": api_calls, "pipelines": {}}
    for name in pipelines:
        rows = [g for g in graded if g.pipeline == name]
        ans = [g for g in rows if g.source]
        oos = [g for g in rows if not g.source]
        e2e = [g.retrieval_ms + g.generation_ms for g in rows if g.error is None]
        summary["pipelines"][name] = {
            "questions": len(rows),
            "correct": sum(g.correct for g in rows),
            "answerable_correct": sum(g.correct for g in ans),
            "answerable_total": len(ans),
            "refused_correctly": sum(g.correct for g in oos),
            "oos_total": len(oos),
            "phrase_ok": sum(g.phrase_ok for g in ans),
            "citation_ok": sum(g.citation_ok for g in ans),
            "errors": sum(g.error is not None for g in rows),
            "retrieval_p50_ms": statistics.median(g.retrieval_ms for g in rows) if rows else 0.0,
            "gen_p50_ms": statistics.median([g.generation_ms for g in rows if g.error is None] or [0.0]),
            "e2e_p50_ms": statistics.median(e2e) if e2e else 0.0,
            "e2e_p95_ms": statistics.quantiles(e2e, n=20)[-1] if len(e2e) > 1 else 0.0,
            "prompt_tokens": sum(g.prompt_tokens for g in rows),
            "completion_tokens": sum(g.completion_tokens for g in rows),
            "cost_usd_standalone": round(cost_usd(Usage(prompt_tokens=sum(g.prompt_tokens for g in rows), completion_tokens=sum(g.completion_tokens for g in rows)), rates), 6),
        }
    unique = {g.prompt_key: g for g in graded if g.error is None}.values()
    total = Usage(prompt_tokens=sum(g.prompt_tokens for g in unique), completion_tokens=sum(g.completion_tokens for g in unique))
    summary["unique_prompts"] = len(unique)
    summary["total_cost_usd_unique_calls"] = round(cost_usd(total, rates), 6)
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": [g.model_dump() for g in graded]}, indent=2), encoding="utf-8")
    return summary


def format_summary(s: dict[str, Any]) -> str:
    b, i = s["pipelines"]["baseline_fixed_vector"], s["pipelines"]["improved_hybrid_rerank"]
    rows = [
        ("Answers correct (strict)", f"{b['correct']}/30", f"{i['correct']}/30"),
        ("Answerable correct", f"{b['answerable_correct']}/27", f"{i['answerable_correct']}/27"),
        ("Out-of-scope refused", f"{b['refused_correctly']}/3", f"{i['refused_correctly']}/3"),
        ("Correct citation", f"{b['citation_ok']}/27", f"{i['citation_ok']}/27"),
        ("Retrieval p50 (ms)", f"{b['retrieval_p50_ms']:.1f}", f"{i['retrieval_p50_ms']:.1f}"),
        ("Generation p50 (ms)", f"{b['gen_p50_ms']:.0f}", f"{i['gen_p50_ms']:.0f}"),
        ("End-to-end p50 (ms)", f"{b['e2e_p50_ms']:.0f}", f"{i['e2e_p50_ms']:.0f}"),
        ("End-to-end p95 (ms)", f"{b['e2e_p95_ms']:.0f}", f"{i['e2e_p95_ms']:.0f}"),
        ("Tokens in/out", f"{b['prompt_tokens']}/{b['completion_tokens']}", f"{i['prompt_tokens']}/{i['completion_tokens']}"),
        ("Est. cost (USD)", f"{b['cost_usd_standalone']:.4f}", f"{i['cost_usd_standalone']:.4f}"),
    ]
    lines = [f"Gemini RAG answer evaluation - model {s['model']} (30 labelled questions)",
             f"{'Metric':<26}{'Baseline':>14}{'Improved':>14}", "-" * 54]
    lines += [f"{n:<26}{x:>14}{y:>14}" for n, x, y in rows]
    lines += ["", f"Unique prompts sent: {s['unique_prompts']}  |  total est. cost (unique calls): ${s['total_cost_usd_unique_calls']:.4f}",
              f"Rates (USD per 1M tokens): input {s['rates_usd_per_1M']['input']}, output {s['rates_usd_per_1M']['output']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--limit", type=int, default=None, help="first N questions only (smoke test)")
    p.add_argument("--out-dir", type=Path, default=OUT)
    a = p.parse_args()
    pricing = json.loads((ROOT.parent / "day11" / "pricing.json").read_text(encoding="utf-8"))["models"]
    if a.model not in pricing:
        raise SystemExit(f"No price for {a.model} in day11/pricing.json; refusing to invent one.")
    summary = run(GeminiClient(load_key()), a.model, pricing[a.model], a.limit, a.out_dir)
    text = format_summary(summary)
    (a.out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
