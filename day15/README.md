# Day 15 – MCP, memory and multi-agent systems
From E:\ai-lab (PowerShell), reuse the existing uv project. No paid LLM call is required for these deterministic integration exercises.

```powershell
uv add 'mcp<2' 'langgraph<2' chromadb tiktoken pydantic scikit-learn numpy python-docx
uv sync
uv run python day15/run.py local | Tee-Object day15/outputs/local.txt
uv run pytest day15/test_core.py -q | Tee-Object day15/outputs/tests.txt
uv run python day15/client.py | Tee-Object day15/outputs/mcp.txt
uv run python day15/run.py chroma | Tee-Object day15/outputs/chroma.txt
uv run python day15/supervisor.py | Tee-Object day15/outputs/supervisor.txt
```

For MCP Inspector, start the read-only stdio server using an ephemeral token:
```powershell
$env:DAY15_MCP_TOKEN = [guid]::NewGuid().ToString('N')
$env:DAY15_WRITE_SCOPE = '0'
npx -y @modelcontextprotocol/inspector uv run python day15/server.py
```
In Inspector connect, list tools/resources, call search_docs with `minimum password length`, get_ticket with `T001`, and verify creation is denied. For Claude Code register a local stdio server using `claude mcp add --transport stdio --env DAY15_MCP_TOKEN=$env:DAY15_MCP_TOKEN --env DAY15_WRITE_SCOPE=0 day15-helpdesk -- uv run python day15/server.py` (verify CLI syntax with help). Avoid committing local client configuration or tokens. Stdio relies on trusted local process access; token enforcement is at the optional HTTP boundary, not stdio. For HTTP tests run `uv run python day15/server.py --http` in a terminal with the token set; a request to http://127.0.0.1:8765/mcp without Bearer token must return 401. Verify authorized requests through Inspector with Streamable HTTP transport and the Bearer header. Keep the server local; this is not production OAuth. The client script exercises exact single-use write approval with training data only. Do not authorize arbitrary model writes. 

The Day 12/13 training policy corpus and TF-IDF/BM25/RRF retriever are bundled; helpdesk operations follow Day 14 mock API semantics. The local result log and capture are from the preparation environment. Chroma, FastMCP and LangGraph were unavailable there. Finish those integration checks before claiming the lab passes. Context counts use cl100k_base if available, otherwise a byte proxy; provider token accounting may differ. If tokenizer data is not cached, install/cache it or use an available provider countTokens endpoint with non-sensitive training strings only. The short-term summary uses deterministic compaction and explicit retained facts. Chroma uses local hashing vectors, not a remote embedding service. No real IT accounts are touched.

Evidence: run the checks above; capture Inspector and Claude client, memory and supervisor output. Use the included Word document and replace numbered yellow placeholders with actual captures. Update measured values and completion wording only after verification. For actual terminal screenshots use Windows Snipping Tool if the CLI cannot capture the GUI.
