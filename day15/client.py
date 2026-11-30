import asyncio
import os
import secrets
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT=Path(__file__).resolve().parent
async def run():
    env=dict(os.environ,DAY15_MCP_TOKEN=secrets.token_urlsafe(32),DAY15_WRITE_SCOPE='1',DAY15_APPROVED_SUBJECT='VPN unavailable')
    async with stdio_client(StdioServerParameters(command=sys.executable,args=[str(ROOT/'server.py')],env=env)) as (r,w):
        async with ClientSession(r,w) as s:
            await s.initialize()
            print('Tools:',[t.name for t in (await s.list_tools()).tools]); print('Resources:',[str(r.uri) for r in (await s.list_resources()).resources])
            for name,args in [('search_docs',{'query':'minimum password length'}),('search_kb',{'query':'remote access VPN'}),('get_ticket',{'ticket_id':'T001'}),('create_ticket',{'subject':'different subject'}),('create_ticket',{'subject':'VPN unavailable'}),('create_ticket',{'subject':'VPN unavailable'})]:
                result=await s.call_tool(name,args); print(name, result.content)
            print('Resource:',(await s.read_resource('helpdesk://policy')).contents)
if __name__=='__main__': asyncio.run(run())
