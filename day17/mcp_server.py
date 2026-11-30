"""Local stdio MCP tools; approval supplied by trusted operator environment only."""
import json
import os

from helpdesk import Helpdesk
from mcp.server.fastmcp import FastMCP
from ops import Policy

approval=json.loads(os.environ.get('DAY17_APPROVAL','null'))
if approval:approval=tuple(approval)
desk=Helpdesk(approval); policy=Policy(); mcp=FastMCP('Day17 Helpdesk')
@mcp.tool()
def check_ticket(ticket_id:str)->dict:return desk.execute('check_ticket',{'ticket_id':ticket_id})
@mcp.tool()
def reset_password(username:str)->dict:return desk.execute('reset_password',{'username':username})
@mcp.tool()
def create_ticket(subject:str)->dict:return desk.execute('create_ticket',{'subject':subject})
@mcp.tool()
def search_kb(query:str)->dict:
    a,c=policy.ask(query,True);return {'answer':a,'citation':c}
if __name__=='__main__':mcp.run(transport='stdio')
