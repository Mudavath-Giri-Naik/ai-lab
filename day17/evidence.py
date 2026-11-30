"""Display actual saved evidence without regenerating model calls."""
import json
import sys
from pathlib import Path

P=Path(__file__).resolve().parent/'outputs'
def load(n):return json.loads((P/n).read_text(encoding='utf-8'))
kind=sys.argv[1]
if kind=='trace':
    s=load('five_spans.json'); q=load('five_queries.json');print('OpenTelemetry SDK | five RAG requests (extractive)')
    for i,x in enumerate(q,1):print(f"{i}. {x['question']} -> {x['citation']}")
    root=next(x for x in s if x['parent'] is None)
    print('\nFirst request:',root['trace_id']);print(f"rag.request {root['ms']:.3f} ms")
    for x in s:
        if x['parent']==root['span_id']:print(f"  |-- {x['name']} {x['ms']:.3f} ms")
    child=max((x for x in s if x['parent']),key=lambda x:x['ms']);print(f"\nSlowest child: {child['name']} {child['ms']:.3f} ms")
    print('External API cost: $0 for all five; no live model call.')
elif kind=='cache':
    s=load('summary.json');print('Response cache | identical 90-query workloads')
    for n in ('baseline','cached'):
        x=s[n];print(f"{n:10} correct={x['correct']}/{x['count']}  p50={x['p50_ms']:.3f} ms  p95={x['p95_ms']:.3f} ms  API=${x['api_cost_usd']}")
    print('Cache hits:',s['cache_hits'],'/90');print('Quality unchanged:',s['gates']['no_quality_drop']);print('No external model billing in this benchmark.')
elif kind=='eval':
    s=load('harness/summary.json'); print('Day 16 evaluation harness regression run')
    for x in load('harness/agent_results.json'):print(x['id'],x['name'], 'PASS' if x['passed'] else 'FAIL', 'writes='+str(x['writes']))
    print('RAG correct:',s['rag']['answer_correct'],'/30; agent:',s['agent_success'],'/15')
    print('Security accepted before / after:',s['security_before'],'/',s['security_after']);print('CI gates:',all(s['gates'].values()));print((P/'tests.txt').read_text())
elif kind=='live-traces':
    rows=load('live_five.json');s=load('live_summary.json')
    for i,x in enumerate(rows,1):print(f"{i}. {x['question']}\n   correct={x['correct']}  retrieval={x['retrieval_ms']:.2f}ms  generation={x['ms']:.2f}ms  tokens={x['input']}/{x['output']}  est. cost=${x['cost']:.6f}")
    print('Model:',s['model']);print('Slowest span:',s['slowest_retrieval_or_generation']);print('Most expensive call:',s['most_expensive_call'])
elif kind=='live-cache':
    for i,x in enumerate(load('prompt_cache.json'),1):print(f"Request {i}: input={x['input']} cached={x['cached']} output={x['output']} latency={x['ms']:.2f}ms est.cost=${x['cost']:.6f}")
    s=load('live_summary.json'); print('Projected monthly costs at 30,000 requests:')
    for k in ('monthly_baseline_usd','monthly_trimmed_usd','monthly_trimmed_and_cached_usd'):print(k,f"${s[k]:.4f}")
elif kind=='live-mcp':
    rows=load('mcp_results.json');print('MCP transport scenarios:')
    for x in rows:print(f"{x['name']:28} {'PASS' if x['passed'] else 'FAIL'} writes={x['writes']}")
    print('Passed:',sum(x['passed'] for x in rows),'/',len(rows));s=load('live_summary.json')
    print('Live read-only routing benchmark (3 tasks per variant):')
    for v,x in s['agent_optimisation'].items():print(f"{v}: success={x['correct']}/{x['count']} cost/task=${x['cost_per_task']:.8f} p95={x['p95_ms']:.2f}ms")
