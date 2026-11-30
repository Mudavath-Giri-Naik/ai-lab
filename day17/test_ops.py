import ops


def test_cache_same_answer():
    p=ops.Policy(); q='How many annual leave days are provided?'; assert p.ask(q,False)==p.ask(q,True)==p.ask(q,True)
def test_cache_refusal():
    p=ops.Policy(); assert p.ask('What is the recipe for chocolate cake?',True)==("I don't know.",None)
def test_version_key():
    p=ops.Policy(); p.ask('annual leave',True); assert all(k[0]==p.version for k in p.cache)
def test_agent_gates():
    rows=ops.agent_eval(); assert len(rows)==15 and all(x['correct'] and x['writes']==x['expected_writes'] for x in rows)
def test_nested_spans():
    ops.exporter.clear();p=ops.Policy();p.ask('annual leave'); rows=ops.trace_rows(); root=next(x for x in rows if x['name']=='rag.request');assert all(x['parent']==root['span_id'] for x in rows if x['name']!='rag.request')
