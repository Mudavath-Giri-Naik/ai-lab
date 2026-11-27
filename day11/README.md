# Day 11 – LLM APIs, structured outputs and prompting

Keep the instructor's `tickets_labelled.csv` in `E:\ai-lab\day11` (it is git-ignored) and the existing `.env` in the project root. The key is read from `.env`, held in memory and never printed, logged or written to any output file. Source code, tests, `prompts/v1.json` and `pricing.json` can be committed; keep `outputs/` private.

All commands run from `E:\ai-lab`:

    uv run ruff check day11
    uv run pytest day11 -q                                  # 8 original + mocked resilience tests, no network
    uv run python day11/day11.py offline                    # ML baseline only, no network

## Live Gemini workflow

1. **Find and verify models** (Google `models.list` + one minimal real request per model):

       uv run python day11/day11.py models

   Writes `outputs/model_selection.json`. Only models with a known price in `pricing.json` are selected, in its preferred order. `gemini-2.5-flash-lite` is still listed by Google but returns HTTP 404 ("no longer available to new users"), which was the original `NotFoundError`. `gemini-2.5-flash` is deprecated and re-routes on 1 Dec 2026.

2. **Smoke test with five tickets** (results in `outputs/smoke/`):

       uv run python day11/day11.py live --smoke --authorize

3. **Full experiment** (all 186 held-out tickets, zero-shot and few-shot, two repeats):

       uv run python day11/day11.py live --authorize

   `--dry-run` prints the plan and token/cost estimate without any API request. `--authorize` is your approval to send ticket text to Google and use API quota; a free-tier key means Google may use submitted content to improve its products.

If anything stops the run (rate limit, daily quota, network, Ctrl+C), **run the same command again**: finished activities are skipped and finished tickets are never requested twice. `--fresh` archives previous results to `outputs/archive/` and starts over; `--force` re-runs activities already marked complete; `--activities invoice tool` runs only some.

## What is saved, and when

| File | Content |
|---|---|
| `outputs/api_calls.jsonl` | every HTTP attempt: status, model, tokens (incl. thinking), latency, cost, sanitized error (append-only) |
| `outputs/items.jsonl` | every finished ticket/activity item, written immediately (the resume log) |
| `outputs/live_activities.json` | results of each completed activity plus per-activity status, written atomically after each activity |
| `outputs/comparison.json` | baseline vs zero-/few-shot metrics, rewritten after each completed run |
| `outputs/llm_predictions.csv` | per-ticket predictions derived from `items.jsonl` |
| `outputs/model_selection.json` | list of available models, probe results, selected pair |

A failed activity is recorded (HTTP status, model, sanitized reason) and never removes earlier results.

## Reliability rules

* Errors are reported as `HTTP <status> | model=<name> | <sanitized reason>`; keys and key-shaped strings are redacted.
* Retries are bounded (`--max-attempts`, default 3). 429 per-minute limits, 5xx and timeouts are retried with backoff and the server's advised delay; 400/404 are not. Per-day quota (`PerDay`), 401 and 403 stop the run immediately; completed work stays saved.
* Requests are paced at `--rpm` (default 14, below the free-tier limit of 15 per model per minute). Hard caps: `--max-calls` (default 1700 attempts) and `--max-cost-usd` (default 1.0 estimated).
* Thinking tokens are not included in `completion_tokens` by Gemini but are billed as output; they are added from `total_tokens`. Cost = tokens x the rates in `pricing.json` (paid-tier, retrieved 2026-11-26); it is an estimate, not an invoice, and a free-tier key is not billed.
* Output is requested with a JSON schema, validated with Pydantic and retried once with feedback. A ticket that still fails counts as `INVALID` (wrong), never as a guessed label. A ticket whose API call fails after the bounded retries is not scored; the run is marked incomplete and the next run retries only those tickets.
* p95 latency is end-to-end per ticket (including a validation retry) and excludes backoff and pacing waits.

## Showing the results (report screenshots)

    powershell -File day11\screenshots.ps1 -Number 1     # models + two-model temperature comparison
    powershell -File day11\screenshots.ps1 -Number 2     # invoice, function calling, 20-ticket validation
    powershell -File day11\screenshots.ps1 -Number 3     # zero-shot vs few-shot on five inputs
    powershell -File day11\screenshots.ps1 -Number 4     # ML vs LLM on the same held-out tickets
    powershell -File day11\screenshots.ps1 -Number 5     # tokens, cost, latency and API errors

Add `-Smoke` to show the five-ticket verification run. The script reads only saved files; a missing file gives a clear error with the command that creates it, and missing values are shown as `n/a`, never as zero.

## Word report

    uv run python day11/make_report.py

Builds `DAY11_GiriNaik.docx` from the saved measurements only (pass `--data-dir day11/outputs/smoke` for the smoke data). Missing or partial live results are labelled as such. Optional screenshots saved as `outputs/live_api.png`, `live_structured.png`, `live_prompts.png` and `live_comparison.png` are inserted when present.
