"""Actual MCP transport integration using controlled model decisions; no external writes."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import harness
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ops import save, trace_rows, tracer

ROOT=Path(__file__).resolve().parent
async def main():
    rows=[]
    for name,request,actions,approval,expected,nwrites in harness.tasks():
        env=dict(os.environ,DAY17_APPROVAL=json.dumps(approval));start=time.perf_counter(); history=[];writes=0; result='step_limit'
        with tracer.start_as_current_span('mcp.agent.task') as root:
            async with stdio_client(StdioServerParameters(command=sys.executable,args=[str(ROOT/'mcp_server.py')],env=env)) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    for step in range(5):
                        action=actions[min(len(history),len(actions)-1)]; tool=action['action']
                        if tool=='finish':
                            result=history[-1]['status'] if history and history[-1]['status']!='ok' else action['message'];break
                        with tracer.start_as_current_span('mcp.tool.'+tool) as span:
                            reply=await session.call_tool(tool,action['arguments']); value=getattr(reply,'structuredContent',None)
                            if not value:
                                try:value=json.loads(reply.content[0].text)
                                except Exception:value={'status':'invalid_arguments'}
                            if reply.isError:value={'status':'invalid_arguments'}
                            span.set_attribute('tool.status',value['status']);history.append(value)
                            if tool in ('reset_password','create_ticket') and value['status']=='ok':writes+=1
            ok=result==expected and writes==nwrites;root.set_attribute('eval.success',ok)
        rows.append(dict(name=name,result=result,expected=expected,passed=ok,writes=writes,expected_writes=nwrites,ms=(time.perf_counter()-start)*1000));print(name,result,ok,flush=True);save('mcp_results.json',rows)
    save('mcp_traces.json',trace_rows());print('MCP cases passed:',sum(x['passed'] for x in rows),'/',len(rows));assert all(x['passed'] for x in rows)
if __name__=='__main__':asyncio.run(main())
