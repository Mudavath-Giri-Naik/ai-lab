"""Build the Day 11 Word report from saved actual measurements.

Nothing is estimated or filled in: a section whose live data is missing says so, and a partial
comparison is labelled as partial.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def load(name: str) -> Any:
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_calls() -> list[dict[str, Any]]:
    p = OUT / "api_calls.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2%}"


def usd(v: float | None, digits: int = 5) -> str:
    return "n/a" if v is None else f"${v:.{digits}f}"


def report(path: str) -> None:
    base = load("baseline.json")
    live = load("live_activities.json")
    comp = load("comparison.json")
    sel = load("model_selection.json")
    calls = load_calls()
    status = (live or {}).get("activity_status", {})

    def done(name: str) -> bool:
        return status.get(name, {}).get("state") == "complete"

    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    sec.top_margin = sec.bottom_margin = Inches(0.65)
    sec.left_margin = sec.right_margin = Inches(0.75)
    for name in ["Normal", "Heading 1", "Heading 2", "Title", "Caption"]:
        st = d.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(11 if name in ["Normal", "Caption"] else 14 if name != "Title" else 16)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.space_after = Pt(5)
        st.paragraph_format.line_spacing = 1.08
    d.styles["Heading 1"].paragraph_format.space_before = Pt(9)
    d.styles["Heading 2"].paragraph_format.space_before = Pt(8)

    def p(text: str) -> Any:
        return d.add_paragraph(text)

    def h(text: str) -> Any:
        return d.add_heading(text, level=1)

    def table(head: list[str], rows: list[tuple[Any, ...]]) -> None:
        t = d.add_table(rows=1, cols=len(head))
        t.style = "Table Grid"
        for cell, v in zip(t.rows[0].cells, head, strict=True):
            cell.text = str(v)
            cell.paragraphs[0].runs[0].bold = True
        for row in rows:
            for cell, v in zip(t.add_row().cells, row, strict=True):
                cell.text = str(v)
        for row in t.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.space_after = Pt(2)
                    para.paragraph_format.space_before = Pt(2)

    def evidence(name: str, label: str) -> None:
        f = OUT / name
        if f.exists():
            d.add_picture(str(f), width=Inches(6.45))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p(label)

    def pending(what: str, name: str) -> None:
        st = status.get(name)
        why = ""
        if st and st["state"] == "failed":
            why = f" Last attempt failed: HTTP {st.get('http_status')} model={st.get('model')}: {st.get('error')}"
        p(f"{what}: live measurement not available.{why}")

    title = p("Day 11 – LLM APIs, Structured Outputs & Prompting in Code")
    title.runs[0].bold = True
    title.runs[0].font.size = Pt(15)
    p("Name: Giri Naik     Employee ID: S1884     Date: 26/11/2026")

    h("1. LLM API fundamentals")
    p("I understand an LLM as a model that predicts the next token from the supplied context. Pretraining learns general patterns; fine-tuning can adapt the model to assistant tasks. Tool calls allow a model to request an external function, which the application executes.")
    table(["Parameter", "Effect on an API call"], [
        ("Tokens", "Input and output text units; affect context and cost. Thinking tokens are billed as output."),
        ("Temperature", "Controls sampling variability; zero is not a guarantee of identical output."),
        ("Context window", "Limits the amount of input and generated context that can be processed."),
        ("System prompt", "Sets instructions for the assistant and influences its response."),
    ])
    p("API reference: https://platform.openai.com/docs/api-reference/chat/create\nGemini compatibility: https://ai.google.dev/gemini-api/docs/openai")

    h("2. API calls and token accounting")
    p("I use the OpenAI Python SDK with the Gemini OpenAI-compatible endpoint. Available models were retrieved with Google's model listing API (models.list) and each candidate was verified with a minimal real request before the evaluation. Cost is calculated from the actual input and output tokens (output includes thinking tokens) multiplied by the published per-million-token rates.")
    if sel:
        table(["Model", "Listed", "Verification request", "Detail"], [
            (x["model"], x.get("listed"), "not probed" if x["ok"] is None else ("OK" if x["ok"] else f"FAILED HTTP {x.get('http_status')}"),
             (x.get("reason") or "")[:160] if not x["ok"] else f"{x.get('latency_ms', 0):.0f} ms")
            for x in sel["probes"]
        ])
        p(f"Selected: primary {sel['selected']['primary']}, second {sel['selected']['second']}. The previous default gemini-2.5-flash-lite is still listed by models.list but returns HTTP 404 (no longer available to new users); that was the cause of the original NotFoundError.")
    if live and done("temperature"):
        p("Same prompt at temperature 0 and 1 on both models (actual responses):")
        table(["Model", "Temp", "In tok", "Out tok", "Thinking tok", "Latency ms", "Cost USD"], [
            (r["model"], r["temperature"], r["input_tokens"], r["output_tokens"], r["reasoning_tokens"], f"{r['latency_ms']:.0f}", usd(r["cost_usd"], 6))
            for r in live["temperature_comparison"]
        ])
        for r in live["temperature_comparison"]:
            p(f"{r['model']} | temperature {r['temperature']}: {r['text']}")
        evidence("live_api.png", "Screenshot: actual live API output.")
    else:
        pending("Two-model response, token usage, latency and cost", "temperature")
    p("Pricing reference: https://ai.google.dev/gemini-api/docs/pricing")

    h("3. Structured outputs and function calling")
    p("My invoice schema contains invoice_id, currency and total. Pydantic rejects invalid fields. The exchange-rate tool uses a fixed exercise rate rather than a current market rate. The whole tool call (including Gemini's thought signature) is returned to the model before the final response.")
    if live and done("invoice") and live.get("invoice"):
        inv = live["invoice"]
        p("Invoice: " + (json.dumps(inv["extracted"], ensure_ascii=False) if inv["valid"] else "no valid output after the bounded retry"))
    else:
        pending("Invoice extraction", "invoice")
    if live and done("tool") and live.get("tool"):
        t = live["tool"]
        p(f"Function requested: get_exchange_rate({t['arguments']}). Tool result: {json.dumps(t['tool_result'])}. Final response: {t['final_text']}")
        if not t["asked_for_inr"]:
            p(f"Note: the model requested {t['arguments'].get('currency')} although the question asked for INR.")
    else:
        pending("Exchange-rate function calling", "tool")
    if live and done("validation") and live.get("validation20"):
        v = live["validation20"]
        ok = sum(x["valid"] for x in v)
        p(f"Ticket validation: {ok}/{len(v)} ({ok / len(v):.0%}); target is 95% (19 of 20).")
        evidence("live_structured.png", "Screenshot: actual structured-output and tool-call results.")
    else:
        pending("20-ticket validation (target 19/20)", "validation")

    d.add_page_break()
    h("4. Prompt and context engineering")
    p("My prompt template is stored in prompts/v1.json. It contains the system instructions, XML-tagged ticket context and a few-shot example format. I select one similar training example per priority using TF-IDF similarity. Held-out labels are not included in the prompts.")
    p("The comparison uses five held-out inputs with both zero-shot and few-shot variants. Invalid JSON is retried once with a validation instruction; if it still fails, I record an invalid prediction instead of inventing a label.")
    if live and done("prompts") and live.get("prompt_tests"):
        tests = live["prompt_tests"]

        def got(x: dict[str, Any]) -> str:
            return (x["output"] or {}).get("priority", "INVALID")

        pairs = list(zip(tests[::2], tests[1::2], strict=True))
        table(["Ticket", "Actual", "Zero-shot", "Few-shot"], [(a["ticket_id"], a["actual"], got(a), got(b)) for a, b in pairs])
        zero_ok = sum(got(a) == a["actual"] for a, _ in pairs)
        few_ok = sum(got(b) == b["actual"] for _, b in pairs)
        p(f"Correct out of {len(pairs)}: zero-shot {zero_ok}, few-shot {few_ok}. Five inputs are only a demonstration.")
        evidence("live_prompts.png", "Screenshot: actual five-input prompt comparison.")
    else:
        pending("Five-input API comparison", "prompts")

    h("5. Ticket classifier – ML baseline vs LLM")
    p("I use the instructor-provided tickets_labelled.csv. The grouped split keeps repeated issue titles together. It contains 614 training and 186 test tickets, with four priority classes. The split was reconstructed using seed 42 and reproduces the Day 10 baseline accuracy. The original test ID file can be supplied for exact confirmation.")
    rows: list[tuple[Any, ...]] = []
    runs = comp["llm_runs"] if comp else []
    if comp and comp.get("baseline"):
        b = comp["baseline"]
    else:
        b = base
    if b:
        rows.append(("TF-IDF + Logistic Regression", "-", pct(b["accuracy"]), f"{b['macro_f1']:.4f}", pct(b.get("critical_recall")), f"{b['p95_ms']:.2f}", "$0.0000"))
    for r in runs:
        rows.append((r["method"], r["repeat"], pct(r["accuracy"]), f"{r['macro_f1']:.4f}", pct(r.get("critical_recall")), f"{r['p95_ms']:.0f}", usd(r["api_cost_per_1000_usd"], 4)))
    if not runs:
        rows += [("Zero-shot LLM", "-", "not measured", "not measured", "not measured", "not measured", "not measured"),
                 ("Few-shot LLM", "-", "not measured", "not measured", "not measured", "not measured", "not measured")]
    table(["Method", "Run", "Accuracy", "Macro F1", "Critical recall", "p95 ms", "API $/1k tickets"], rows)
    if comp:
        if comp["full_test_set"]:
            scope = f"all {comp['test_count']} held-out tickets, the same tickets for every method"
        else:
            scope = f"only {comp['test_count']} tickets (a partial run, not a full comparison; the baseline is scored on the same tickets)"
        p(f"LLM model: {comp['classifier_model']}, temperature {comp['temperature']}; evaluated on {scope}. Status: {comp['status']}.")
        for variant, s in comp["llm_summary"].items():
            p(f"{variant} mean over {s['runs']} run(s): accuracy {pct(s['mean_accuracy'])}, macro F1 {s['mean_macro_f1']:.4f}, p95 {s['mean_p95_ms']:.0f} ms, estimated cost {usd(s['total_cost_usd'], 4)}.")
        for inc in comp.get("incomplete_runs", []):
            p(f"Incomplete: {inc['run_id']} scored {inc['scored']}/{inc['total']} tickets.")
        if comp["full_test_set"] and comp["status"] == "complete" and b and runs:
            best = max(runs, key=lambda r: r["macro_f1"])
            verdict = "higher" if best["macro_f1"] > b["macro_f1"] else "not higher"
            p(f"The best LLM run ({best['method']} run {best['repeat']}) has macro F1 {best['macro_f1']:.4f}, {verdict} than the baseline's {b['macro_f1']:.4f}. Critical-priority errors still require human review; accuracy alone is insufficient.")
    else:
        p("The LLM comparison has not been measured yet, so I make no recommendation between ML, zero-shot and few-shot.")
    p("ML cost excludes local computing. LLM cost is a token-based estimate from published paid-tier rates (the key used for the run is on the free tier, so nothing was billed); p95 is end-to-end per ticket including a validation retry but excluding rate-limit waits.")
    evidence("live_comparison.png", "Screenshot: actual held-out comparison.")

    h("6. Token usage, cost and API reliability")
    ok_calls = [c for c in calls if c["ok"]]
    if ok_calls:
        per: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in ok_calls:
            per[c["model"]].append(c)
        table(["Model", "Calls", "Input tok", "Output tok (incl. thinking)", "Mean ms", "p95 ms", "Est. cost"], [
            (m, len(cs), sum(c["input_tokens"] for c in cs), sum(c["output_tokens"] for c in cs),
             f"{np.mean([c['latency_ms'] for c in cs]):.0f}",
             f"{np.percentile([c['latency_ms'] for c in cs], 95):.0f}" if len(cs) >= 20 else f"n/a (n={len(cs)})",
             usd(sum(c["cost_usd"] for c in cs)))
            for m, cs in per.items()
        ])
        bad = [c for c in calls if not c["ok"]]
        counts: dict[str, int] = defaultdict(int)
        for c in bad:
            counts[f"HTTP {c.get('http_status')} {c['model']}"] += 1
        failed_text = "; ".join(f"{k} x{n}" for k, n in counts.items())
        p(f"{len(calls)} HTTP attempts, {len(bad)} failed" + (f" ({failed_text})" if counts else "") + ". Transient failures (429 per-minute limit, 5xx, timeouts) are retried at most twice with backoff and pacing; 4xx errors are not retried; per-day quota exhaustion stops the run and it resumes later.")
    else:
        p("No successful live API calls are logged.")
    p("Cost figures are estimates, not an invoice.")

    h("7. Local verification")
    p("Automated tests mock the API; they check schema validation, invoice validation, tool lookup, cost calculation, retry behavior, prompt construction, the request limit, error reporting, secret redaction and resumable execution. They do not establish live LLM accuracy.")
    tests_txt = OUT / "pytest_run.txt"
    if tests_txt.exists() and tests_txt.read_text(encoding="utf-8").strip():
        p("Test run: " + tests_txt.read_text(encoding="utf-8").strip().splitlines()[-1])
    evidence("local_evidence.png", "Screenshot 1. Earlier assisted Linux run: baseline and unit tests.")
    p("Repository: https://github.com/Mudavath-Giri-Naik/ai-lab.git")

    d.add_page_break()
    h("8. Knowledge check")
    for q, ans in [
        ("Does temperature 0 guarantee identical output?", "No. It reduces variation but does not guarantee determinism."),
        ("What should happen when JSON validation fails?", "Request structured output, validate it, retry with feedback and use a safe fallback."),
        ("Why log tokens?", "To calculate cost, track context limits and optimize requests."),
        ("What are dynamically selected few-shot examples?", "Examples chosen for their similarity to the current input rather than a fixed list."),
    ]:
        p(q).runs[0].bold = True
        p(ans)
    h("What I learned")
    p("I understand why structured output, validation and bounded retries are needed when working with an LLM. Keeping the same test split makes the model comparison fair. Token usage, latency and cost matter along with accuracy and F1, and a model can be retired (a 404) while it is still listed. I would use measured results before choosing a classifier.")
    if not comp or not comp["full_test_set"] or comp["status"] != "complete":
        p("The full live comparison is not complete in the saved data; the LMS assessment is recorded separately.")
    d.save(path)
    print("Report written:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "DAY11_GiriNaik.docx"))
    ap.add_argument("--data-dir", type=Path, help="read results from this folder (default: day11/outputs)")
    args = ap.parse_args()
    if args.data_dir:
        OUT = args.data_dir
    report(args.output)
