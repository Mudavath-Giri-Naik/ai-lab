from typing import TypedDict

from core import Desk, route, worker
from langgraph.graph import END, START, StateGraph


class State(TypedDict,total=False):
    query:str
    handled_by:str
    result:dict
    response:str

def main():
    desk=Desk('local-test-token')
    def research(s): return {'handled_by':'researcher','result':worker(s['query'],desk)}
    def math(s): return {'handled_by':'math','result':worker(s['query'],desk)}
    def combine(s): return {'response':str(s['result'])}
    g=StateGraph(State); g.add_node('researcher',research); g.add_node('math',math); g.add_node('combine',combine)
    g.add_conditional_edges(START,lambda s:route(s['query']),{'researcher':'researcher','math':'math'})
    for n in ('researcher','math'): g.add_edge(n,'combine')
    g.add_edge('combine',END); app=g.compile()
    for q in ('minimum password length','Calculate 12 * 8','remote access VPN'):
        s=app.invoke({'query':q}); print(q,'->',s['handled_by'],s['response']); assert s['handled_by']==route(q)
if __name__=='__main__': main()
