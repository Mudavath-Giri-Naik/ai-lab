"""FastMCP stdio server; local transport inherits trusted process environment."""
import os
import sys

from core import Desk
from mcp.server.fastmcp import FastMCP

TOKEN=os.environ.get('DAY15_MCP_TOKEN','')
desk=Desk(TOKEN,os.getenv('DAY15_WRITE_SCOPE')=='1',os.getenv('DAY15_APPROVED_SUBJECT'))
mcp=FastMCP('Day15 Helpdesk',host='127.0.0.1',port=8765)
@mcp.tool()
def search_docs(query:str)->dict:
    """Search the policy corpus using the Day 13 retriever."""
    return desk.search_kb(query)
@mcp.tool()
def search_kb(query:str)->dict:
    """Read policy answers with citations."""
    return desk.search_kb(query)
@mcp.tool()
def get_ticket(ticket_id:str)->dict:
    """Read a training ticket."""
    return desk.get_ticket(ticket_id)
@mcp.tool()
def create_ticket(subject:str)->dict:
    """Create a training ticket only with operator-approved subject and write scope."""
    return desk.create_ticket(subject)
@mcp.resource('helpdesk://policy')
def policy()->str: return desk.resource()
if __name__=='__main__':
    if '--http' in sys.argv:
        import uvicorn
        from starlette.responses import JSONResponse
        app=mcp.streamable_http_app()
        class Bearer:
            async def __call__(self,scope,receive,send):
                if scope['type']=='http':
                    headers=dict(scope['headers']); raw=headers.get(b'authorization',b'').decode()
                    try: desk.auth(raw.removeprefix('Bearer ') if raw.startswith('Bearer ') else '')
                    except PermissionError:
                        await JSONResponse({'error':'unauthorized'},status_code=401)(scope,receive,send); return
                await app(scope,receive,send)
        uvicorn.run(Bearer(),host='127.0.0.1',port=8765)
    else: mcp.run(transport='stdio')
