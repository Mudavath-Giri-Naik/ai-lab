# Day 9 AI Engineering

## Windows setup

Open a PowerShell terminal in VS Code. If you just installed uv or updated your user PATH, restart VS Code so the integrated terminal inherits it.

```powershell
Set-Location E:\ai-lab
uv --version
uv python install 3.12
uv python pin 3.12
uv sync --locked
uv run python --version
```

On first setup, copy `.env.example` to `.env` only if `.env` does not already exist. Set `GEMINI_API_KEY` in that private file. The optional `GEMINI_BASE_URL` and `GEMINI_MODEL` override the defaults in `src/ai_lab/config.py`.

## Exercises

```powershell
uv run python diagnostic.py
uv run python practice.py
uv run jupyter nbconvert --to notebook --execute --inplace overfitting.ipynb
uv run jupyter notebook overfitting.ipynb
```

The diagnostic sends one live HTTPX request to Google's OpenAI-compatible Gemini endpoint, validates the returned ticket with Pydantic, and prints its JSON. HTTP 429 indicates a rate limit or quota issue. HTTP 503 indicates temporary unavailability. Each rerun sends a new request.

The practice script validates example tickets and times the same five simulated calls sequentially and concurrently. The notebook compares training and held-out prediction errors on a seeded dataset. Use Ctrl+C in the Jupyter terminal and confirm shutdown when finished.

## Project checks

```powershell
uv run ruff check .
uv run pytest -v
uv run pre-commit install
uv run pre-commit run --all-files
```

The async HTTP client in `src/ai_lab/client.py` uses a five-second timeout and at most three attempts. The automated HTTP tests use mocked responses and work offline.
