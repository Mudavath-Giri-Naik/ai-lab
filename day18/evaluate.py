from app import create_app
from fastapi.testclient import TestClient
from retrieval import LABELS

c=TestClient(create_app(keys={'eval':'eval-only'},limit=100))
correct=0
for i,(q,src,phrase) in enumerate(LABELS,1):
    r=c.post('/ask',json={'question':q},headers={'Authorization':'Bearer eval-only'})
    d=r.json(); ok=r.status_code==200 and ((d['citation'] is None) if src is None else (d['citation']==src+':1' and phrase.lower() in d['answer'].lower()))
    correct+=ok; print(f'{i:02d} {"PASS" if ok else "FAIL"} | {q} | {d.get("citation")}')
print(f'RAG evaluation: {correct}/30; gate >= 27/30: {correct>=27}')
assert correct>=27
