# Day 14
From E:\ai-lab:
```powershell
uv add pydantic openai python-dotenv langgraph langchain-core python-docx
uv run python day14/agent.py lab
uv run python day14/agent.py workflow
uv run pytest day14/test_agent.py -q
uv run python day14/graph.py
uv run python day14/agent.py live
```
The last command uses the existing .env and makes real API calls. Set DAY14_MODEL to a supported model if needed. Mock IT services only. The graph uses a scripted fixture unless a model is supplied. The report contains local test output and highlighted spaces for additional evidence. Do not commit .env or secrets.

## Additional commands
```powershell
$env:DAY14_MODEL = "gemini-3.5-flash-lite"   # optional override; .env is not modified
uv run python day14/agent.py live-scenarios   # live-model run of the helpdesk scenarios (non-deterministic)
uv run python day14/compare.py                # plain Python vs LangGraph code-line comparison
.\day14\screenshots.ps1 1                     # also 2 and 3: evidence screens read from day14/outputs
```
`day14/outputs` holds the saved results. Deterministic results (`lab.txt`, `tests.txt`, `graph.txt`, `workflow.txt`) are kept separate from live-model results (`live*.txt`, `live_scenarios.json`).
