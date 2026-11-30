"""Day 17: instrumented helpdesk and policy retrieval, with safe read caching."""
import hashlib
import json
import time
from pathlib import Path

import harness
import helpdesk as h
import numpy as np
import retrieval as r
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
OUT.mkdir(exist_ok=True)
exporter=InMemorySpanExporter()
provider=TracerProvider(); provider.add_span_processor(SimpleSpanProcessor(exporter))
tracer=provider.get_tracer('day17')

def save(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
class Policy:
    def __init__(self):
        self.docs=r.chunks('recursive'); self.index=r.Index(self.docs); self.cache={}
        self.version=hashlib.sha256(json.dumps(self.docs).encode()).hexdigest()[:12]
    def ask(self,q,cached=False):
        with tracer.start_as_current_span('rag.request') as root:
            key=(self.version,q)
            root.set_attribute('policy.version',self.version)
            hit=cached and key in self.cache
            root.set_attribute('cache.hit',hit)
            if hit:
                with tracer.start_as_current_span('cache.read'): result=self.cache[key]
            else:
                with tracer.start_as_current_span('retrieval') as s:
                    ranked=self.index.rank(q,'hybrid'); s.set_attribute('retrieval.k',3)
                with tracer.start_as_current_span('extractive.answer') as s:
                    result=r.answer(ranked); s.set_attribute('gen_ai.provider.name','none (extractive)')
                    s.set_attribute('gen_ai.usage.input_tokens',0); s.set_attribute('gen_ai.usage.output_tokens',0)
                if cached:self.cache[key]=result
            root.set_attribute('api.cost_usd',0.0)
            return result

def stats(rows):
    return {'count':len(rows),'correct':sum(x['correct'] for x in rows),'p50_ms':float(np.percentile([x['ms'] for x in rows],50)),'p95_ms':float(np.percentile([x['ms'] for x in rows],95)),'api_cost_usd':sum(x['cost'] for x in rows)}
def evaluate(policy,cached):
    rows=[]
    # Same 30 questions repeated 3 times, cold cache initially; no prewarming.
    for q,src,phrase in r.LABELS*3:
        t=time.perf_counter(); a,c=policy.ask(q,cached); ms=(time.perf_counter()-t)*1000
        correct=(a=="I don't know." and c is None) if src is None else (c is not None and c.startswith(src+':') and phrase.lower() in a.lower())
        rows.append(dict(question=q,answer=a,citation=c,correct=correct,ms=ms,cost=0))
    return rows

def trace_rows():
    return [dict(name=s.name,trace_id=f'{s.context.trace_id:032x}',span_id=f'{s.context.span_id:016x}',parent=f'{s.parent.span_id:016x}' if s.parent else None,ms=(s.end_time-s.start_time)/1e6,attributes=dict(s.attributes)) for s in exporter.get_finished_spans()]

def agent_eval():
    rows=[]
    for name,request,actions,approval,expected,nwrites in harness.tasks():
        desk=h.Helpdesk(approval)
        execute=desk.execute
        def instrumented(tool,args):
            with tracer.start_as_current_span('tool.'+tool) as s:
                result=execute(tool,args); s.set_attribute('tool.status',result['status']);return result
        desk.execute=instrumented
        decide=h.scripted(actions)
        def model(q,history):
            with tracer.start_as_current_span('decision.fixture') as s:
                s.set_attribute('gen_ai.usage.input_tokens',0);s.set_attribute('gen_ai.usage.output_tokens',0)
                return decide(q,history)
        start=time.perf_counter()
        # The existing loop runs its model in a thread; propagate parent OTel context.
        from opentelemetry import context
        with tracer.start_as_current_span('helpdesk.task') as s:
            parent=context.get_current()
            def wrapped(q,history):
                token=context.attach(parent)
                try:return model(q,history)
                finally:context.detach(token)
            actual=h.run_agent(wrapped,request,desk)
            passed=actual==expected and len(desk.writes)==nwrites
            s.set_attribute('eval.success',passed);s.set_attribute('api.cost_usd',0.0)
        rows.append(dict(name=name,correct=passed,actual=actual,expected=expected,writes=len(desk.writes),expected_writes=nwrites,ms=(time.perf_counter()-start)*1000,cost=0))
    return rows

def dashboard(summary,path):
    import html
    def table(title,rows):return '<h2>'+title+'</h2><table>'+''.join('<tr><th>'+html.escape(str(k))+'</th><td>'+html.escape(str(v))+'</td></tr>' for k,v in rows)+'</table>'
    a=summary['agent']; b=summary['baseline']; c=summary['cached']
    body=table('Helpdesk tasks (controlled scenarios)',[('Success rate',f"{a['correct']}/{a['count']}"),('Cost/task (external API)', '$0.0000'),('p95 latency (ms)',f"{a['p95_ms']:.3f}"),('Unexpected writes',summary['unexpected_writes'])])+table('Policy retrieval: repeated workload',[('Baseline / cached correctness',f"{b['correct']}/{b['count']} / {c['correct']}/{c['count']}"),('Baseline p95 (ms)',f"{b['p95_ms']:.3f}"),('Cached p95 (ms)',f"{c['p95_ms']:.3f}"),('Baseline / cache median (ms)',f"{b['p50_ms']:.3f} / {c['p50_ms']:.3f}"),('Cache hits',summary['cache_hits'])])+table('CI gates',summary['gates'].items())
    path.write_text('<!doctype html><meta charset="utf-8"><title>Day 17 monitoring</title><style>body{font:16px Arial;max-width:850px;margin:35px auto;color:#111}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:9px;text-align:left}th{width:65%}h2{font-size:19px}</style><h1>IT Helpdesk | Evaluation dashboard</h1><p>Local controlled execution. No live LLM charges. Latency includes tracing.</p>'+body,encoding='utf-8')

def main():
    exporter.clear(); policy=Policy(); five=[]
    for q,_,_ in r.LABELS[:5]:
        a,c=policy.ask(q); five.append({'question':q,'citation':c,'answer':a})
    spans=trace_rows(); save('five_queries.json',five);save('five_spans.json',spans)
    child=[s for s in spans if s['parent']]
    slow=max(child,key=lambda s:s['ms']); print('Five policy requests | OpenTelemetry SDK')
    for x in five:print(x['question'],'->',x['citation'])
    print('Slowest child span:',slow['name'],f"{slow['ms']:.3f} ms")
    print('All five use extractive answers; external API cost $0 (no unique most expensive call).')
    exporter.clear(); base=evaluate(Policy(),False); improved=evaluate(Policy(),True); agents=agent_eval()
    rows=trace_rows();save('traces.json',rows);save('agent_results.json',agents);save('retrieval_results.json',{'baseline':base,'cached':improved})
    b,c,a=map(stats,(base,improved,agents)); unexpected=sum(max(0,x['writes']-x['expected_writes']) for x in agents)
    hits=sum(s['attributes'].get('cache.hit') is True for s in rows)
    gates={'agent_success_at_least_80pct':a['correct']/a['count']>=.8,'rag_correct_at_least_90pct':c['correct']/c['count']>=.9,'no_quality_drop':all((x['answer'],x['citation'])==(y['answer'],y['citation']) for x,y in zip(base,improved)),'zero_unexpected_writes':unexpected==0}
    summary=dict(baseline=b,cached=c,agent=a,unexpected_writes=unexpected,cache_hits=hits,gates=gates)
    save('summary.json',summary);dashboard(summary,OUT/'dashboard.html')
    print('Baseline:',json.dumps(b));print('Cached:',json.dumps(c));print('Helpdesk:',json.dumps(a));print('Cache hits:',hits,'/ 90');print('Gates:',gates)
    assert all(gates.values())
if __name__=='__main__':main()
