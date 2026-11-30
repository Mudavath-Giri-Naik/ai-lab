# Day 17 — LLMOps mini-project
Extract the day17 folder into E:\ai-lab. All policy and ticket data are training examples from earlier days. No production services are modified. The local evaluation uses controlled model decisions and extractive policy answers. The live runner sends only the exercise corpus and read-only training requests to Gemini and Langfuse. Obtain permission first. Do not commit secrets or private traces.

## Local checks (already run during preparation)
From repository root:
```
uv add numpy scikit-learn pydantic pytest opentelemetry-sdk httpx python-dotenv
uv run python day17/ops.py
uv run python day17/harness.py
uv run pytest day17/test_ops.py day17/test_harness.py -q
```
The local dashboard is `day17/outputs/dashboard.html`. Local traces are real OpenTelemetry SDK spans. The repeated workload is 30 labelled queries repeated three times; caching only read-only policy responses within a versioned corpus. No model usage is billed locally. Avoid claiming this proves live LLM quality.

## Remaining integrations
```
uv add 'mcp<2' langfuse python-docx
uv run python day17/mcp_check.py
```
Use a Langfuse project (cloud or local Docker) and put LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL in the existing root .env. Some SDK versions use LANGFUSE_HOST; check installed documentation. Do not print credentials. Use existing Gemini key and a verified supported model. Check provider rates for your account, including cached-input rate, before running. The following is the command shape; replace RATE values with verified numbers and MODEL with supported model. Only 10 generation requests planned (5 RAG, 2 caching trials, 3 agent decisions). Stop and diagnose provider errors rather than repeatedly retrying.
```
uv run python day17/live.py --authorize --model MODEL --input-rate RATE --output-rate RATE --cached-rate RATE
```
Open Langfuse project UI and confirm five RAG traces, nested retrieval and generation spans, usage/cost and slowest span. Zero cached tokens is a valid observation; don't invent a provider cache hit. The local response cache and exact read-only route are separate mechanisms. Live read-route benchmark uses three ticket requests; no writes are delegated to the model. Monthly cost model uses 30 days and projected trimming/cache fractions; not a measured monthly bill.

## CI and screenshots
Copy `day17/ci/day17-evals.yml` to `.github/workflows/day17-evals.yml`. After review and permission, push and verify GitHub Actions hosted run. Do not push automatically. Use `day17/screenshots.ps1` for saved results (1–3), hosted Actions (4) and dashboard (5); capture focused terminal excerpts and the real Langfuse UI and hosted Actions run. Update the included Word document only with verified results. The rubric requires a five-minute walkthrough and reviewer assessment, not a self-awarded score.
