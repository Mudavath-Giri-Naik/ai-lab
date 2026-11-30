import asyncio

from app import Ask, Engine, Transient, create_app
from fastapi.testclient import TestClient
from retrieval import LABELS

H={'Authorization':'Bearer test-only'}
Q={'question':LABELS[0][0]}
def client(**kwargs): return TestClient(create_app(keys={'test':'test-only'},**kwargs))
def test_health(): assert client().get('/health').json()['policy_chunks']==20
def test_auth(): assert client().post('/ask',json=Q).status_code==401
def test_validation(): assert client().post('/ask',json={'question':''},headers=H).status_code==422
def test_answer():
    r=client().post('/ask',json=Q,headers=H).json(); assert '18 days' in r['answer'] and r['citation']=='annual_leave:1'
def test_refusal(): assert client().post('/ask',json={'question':LABELS[-1][0]},headers=H).json()['citation'] is None
def test_rate_limit():
    c=client(limit=1); assert c.post('/ask',json=Q,headers=H).status_code==200
    r=c.post('/ask',json=Q,headers=H); assert r.status_code==429 and 'retry-after' in r.headers
def test_stream(): assert '"done": true' in client().post('/ask/stream',json=Q,headers=H).text
def test_metrics():
    c=client(); c.post('/ask',json=Q,headers=H); assert c.get('/metrics',headers=H).json()['requests']==1
def test_retry():
    calls=[]
    async def provider(m,q,c):
        calls.append(m)
        if len(calls)==1: raise Transient(429)
        return {'answer':'18 days','citation':'annual_leave:1'}
    r=asyncio.run(Engine(provider,base=.001).solve(Ask(**Q))); assert r.mode=='primary' and len(calls)==2
def test_fallback():
    async def provider(m,q,c):
        if m=='primary': raise Transient(500)
        return {'answer':'18 days','citation':'annual_leave:1'}
    assert asyncio.run(Engine(provider,base=.001).solve(Ask(**Q))).mode=='fallback'
def test_chaos():
    async def provider(*args): raise Transient(500)
    e=Engine(provider,base=.001)
    for _ in range(3): assert asyncio.run(e.solve(Ask(**Q))).mode=='degraded'
    assert not e.circuits['primary'].permit()
def test_timeout():
    async def provider(*args): await asyncio.sleep(1)
    assert asyncio.run(Engine(provider,timeout=.01,attempts=1,total=.1).solve(Ask(**Q))).mode=='degraded'
def test_bad_citation():
    async def provider(*args): return {'answer':'bad','citation':'invented'}
    assert asyncio.run(Engine(provider).solve(Ask(**Q))).mode=='degraded'
def test_user_isolation():
    c=TestClient(create_app(keys={'a':'a','b':'b'},limit=1))
    for k in ['a','b']: assert c.post('/ask',json=Q,headers={'Authorization':'Bearer '+k}).status_code==200
