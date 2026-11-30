"""Integration checks for token auth (HTTP), input validation and write scope. Tokens are never printed."""
import asyncio
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8765/mcp"
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "verify", "version": "1"}}}
HDR = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def text(result) -> str:
    return result.content[0].text.replace("\n", " ") if result.content else ""


async def http_checks() -> None:
    token = secrets.token_hex(16)
    env = dict(os.environ, DAY15_MCP_TOKEN=token, DAY15_WRITE_SCOPE="0")
    proc = subprocess.Popen([sys.executable, str(ROOT / "server.py"), "--http"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            for _ in range(60):
                try:
                    r = await c.post(URL, json=INIT, headers=HDR)
                    break
                except httpx.TransportError:
                    time.sleep(0.5)
            else:
                raise SystemExit("HTTP server did not start")
            print("HTTP no Authorization header ->", r.status_code)
            r = await c.post(URL, json=INIT, headers={**HDR, "Authorization": "Bearer wrong-token"})
            print("HTTP wrong Bearer token      ->", r.status_code)
            r = await c.post(URL, json=INIT, headers={**HDR, "Authorization": "Bearer " + token})
            print("HTTP correct Bearer token    ->", r.status_code)
        async with streamablehttp_client(URL, headers={"Authorization": "Bearer " + token}) as (r_, w_, _):
            async with ClientSession(r_, w_) as s:
                await s.initialize()
                print("HTTP authorized tools:", [t.name for t in (await s.list_tools()).tools])
                print("HTTP authorized search_docs:", text(await s.call_tool("search_docs", {"query": "minimum password length"})))
                print("HTTP read-only create_ticket:", text(await s.call_tool("create_ticket", {"subject": "VPN unavailable"})))
    finally:
        proc.terminate()
        proc.wait(timeout=10)


async def validation_checks() -> None:
    env = dict(os.environ, DAY15_MCP_TOKEN=secrets.token_hex(16), DAY15_WRITE_SCOPE="0")
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")], env=env)
    async with stdio_client(params, errlog=open(os.devnull, "w")) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            cases = [("get_ticket", {"ticket_id": "invalid"}), ("get_ticket", {"ticket_id": "T001; DROP"}),
                     ("search_docs", {"query": ""}), ("search_docs", {"query": "x" * 501}),
                     ("create_ticket", {"subject": ""}), ("get_ticket", {}),
                     ("create_ticket", {"subject": "VPN unavailable"})]
            for name, args in cases:
                shown = {k: (v if len(str(v)) < 30 else f"<{len(v)} chars>") for k, v in args.items()}
                res = await s.call_tool(name, args)
                print(f"stdio {name}{shown} isError={res.isError} ->", text(res)[:110])


if __name__ == "__main__":
    asyncio.run(http_checks())
    print()
    asyncio.run(validation_checks())
