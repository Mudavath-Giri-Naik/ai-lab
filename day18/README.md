# Day 18 – Deployment and AI Reliability Engineering

Extract this `day18` folder into `E:\ai-lab`. It is a self-contained uv project; previous days are unchanged. The 20 training policy documents and 30 labelled questions are reused from Day 17. The local backend is extractive; Gemini mode is optional and must be verified separately. The service streams a completed answer as SSE chunks rather than streaming raw provider tokens.

From PowerShell:

```powershell
cd E:\ai-lab\day18
uv lock
uv sync
uv run pytest -q 2>&1 | Tee-Object outputs/tests.txt
uv run python evaluate.py 2>&1 | Tee-Object outputs/eval.txt
uv run python chaos.py 2>&1 | Tee-Object outputs/chaos.txt
```

Local HTTP smoke test (use a random ephemeral token and keep it private):

```powershell
$env:DAY18_API_TOKEN = [guid]::NewGuid().ToString('N')
$env:DAY18_PROVIDER = 'local'
$p = Start-Process -FilePath uv -ArgumentList 'run','uvicorn','app:app','--host','127.0.0.1','--port','8000' -PassThru
# Wait until /health responds before the next command.
uv run python smoke.py | Tee-Object outputs/smoke.txt
Start-Process 'http://127.0.0.1:8000/docs'
```

In Swagger, expand POST /ask, click Try it out, enter an authorization header of `Bearer <your temporary token>` and a JSON body with question `How many annual leave days are provided?`, execute. Capture only the response, not request header or curl. Stop the local server before Docker, using the specific server process or Ctrl+C in the terminal that launched it. Do not kill unrelated processes.

Docker Desktop must be running. Use the same terminal token environment:

```powershell
docker build -t day18-policy .
docker run --rm -d --name day18-policy -p 8000:8000 -e DAY18_API_TOKEN day18-policy
uv run python smoke.py | Tee-Object outputs/docker_smoke.txt
docker ps --filter name=day18-policy
docker stop day18-policy
docker compose up -d --build
uv run python smoke.py
docker compose down
```

For live Gemini mode, load the existing parent `.env` safely into environment variables without printing it (use python-dotenv or Claude). Set DAY18_PROVIDER=gemini and verify two distinct supported model IDs in DAY18_PRIMARY_MODEL and DAY18_FALLBACK_MODEL. Then launch the service and run smoke.py once. Provider failure exercises use controlled injected errors; do not force real outages. Do not include credentials in evidence. Default settings: 60 requests/min per authenticated user, single worker, 3 attempts/model, 8-second attempt timeout and 25-second overall deadline. Optional DAY18_USER_TOKENS maps user IDs to distinct secret tokens via JSON. Keep all keys private.

CI: copy ci/day18-evals.yml to E:\ai-lab\.github\workflows\day18-evals.yml; stage only intended files including the generated uv.lock, review staged content for secrets, and push after approval. Verify **Day 18 reliability gates** in GitHub Actions.

Screenshots: `.\screenshots.ps1 -Number 1` through 4 display saved results. Also capture Swagger response and successful hosted Day 18 workflow separately. The supplied Word file contains yellow evidence markers. See CLAUDE_PROMPT.txt.
