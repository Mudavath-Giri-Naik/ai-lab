"""Call a running local or Docker service; never display the token."""
import os

import httpx

url=os.getenv('DAY18_URL','http://127.0.0.1:8000')
h={'Authorization':'Bearer '+os.environ['DAY18_API_TOKEN']}
q={'question':'How many annual leave days are provided?'}
with httpx.Client(base_url=url,timeout=35) as c:
    r=c.get('/health'); r.raise_for_status(); print('GET /health',r.status_code,r.json())
    r=c.get('/docs'); r.raise_for_status(); print('GET /docs',r.status_code,'Swagger UI available')
    r=c.post('/ask',json=q); print('Unauthenticated POST /ask',r.status_code); assert r.status_code==401
    r=c.post('/ask',json=q,headers=h); r.raise_for_status(); print('POST /ask',r.status_code,r.json()); assert r.json()['citation']=='annual_leave:1' and '18 days' in r.json()['answer']
    r=c.post('/ask/stream',json=q,headers=h); r.raise_for_status(); print('POST /ask/stream',r.status_code,r.headers['content-type']); print(r.text[-110:]); assert '"done": true' in r.text
    r=c.get('/metrics',headers=h); r.raise_for_status(); print('GET /metrics',r.json())
