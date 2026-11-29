# Day 16: evaluation and security
Run from E:\ai-lab after extracting day16. No credentials are needed for local runs.

uv add numpy scikit-learn pydantic pytest httpx python-dotenv python-docx
uv run python day16/harness.py
uv run pytest day16/test_harness.py -q

The Day 13 policy corpus and Day 14 helpdesk logic are copied into this folder so previous days are untouched. Model decisions in agent tests are scripted. Security tests inject controlled hostile decisions into a deliberately unsafe comparison dispatcher and the guarded dispatcher, not an external system. The 20 reference labels include 10 extracted answers and 10 deliberately altered negatives; ask a human reviewer to confirm the labels. Review the first 10 actual answers against the policy text. The local run writes datasets and JSON logs.

Live judge (20 requests, resumable): confirm data permission and quota, then `uv run python day16/judge_live.py --authorize --model YOUR_SUPPORTED_GEMINI_MODEL`. Existing .env key is used without displaying it. Review 10-case and 20-case agreement. Results are saved incrementally. Do not use invented data for the judge.

CI: copy day16/ci/day16-evals.yml to .github/workflows/day16-evals.yml at repository root. Commit/push after reviewing data and secrets. Verify the real Actions run. The scheduled job is local-only; it does not require Gemini credentials. Optionally add a separately approved live judge job using a secret and human-reviewed labels.

Pairing: arrange a real QA-track peer red-team review. Record shared artifact/commit, agreed severity, issue, fix and retest, plus five-line reflection. Do not invent a partner or result.

Screenshots: `Get-Content day16/outputs/judge_live.json` (or display selected fields with PowerShell); actual GitHub Actions run; QA shared artifact. Use the document's highlighted placeholders. Update only measured results.
