"""Local helpdesk MCP business logic; no real IT accounts are modified."""
import hmac
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from retriever import Index, answer, chunks

ROOT=Path(__file__).resolve().parent
class Query(BaseModel):
    model_config=ConfigDict(extra='forbid', str_strip_whitespace=True)
    query:str=Field(min_length=1,max_length=500)
class Ticket(BaseModel):
    model_config=ConfigDict(extra='forbid')
    ticket_id:str=Field(pattern=r'^T\d{3}$')
class Subject(BaseModel):
    model_config=ConfigDict(extra='forbid',str_strip_whitespace=True)
    subject:str=Field(min_length=1,max_length=120)
class Desk:
    def __init__(self,token,write=False,approved_subject=None):
        if not token: raise ValueError('Server token required')
        self.token=token; self.write=write; self.approved=approved_subject
        self.tickets={'T001':{'subject':'VPN unavailable','state':'open'}}
        self.index=Index(chunks('recursive'))
    def auth(self,token):
        if not hmac.compare_digest(self.token,token): raise PermissionError('Invalid token')
    def search_kb(self,query):
        q=Query(query=query).query
        a,c=answer(self.index.rank(q,'hybrid'))
        return {'answer':a,'citation':c}
    def get_ticket(self,ticket_id):
        t=Ticket(ticket_id=ticket_id).ticket_id
        return self.tickets.get(t,{'status':'not_found'})
    def create_ticket(self,subject):
        s=Subject(subject=subject).subject
        if not self.write: return {'status':'forbidden'}
        if self.approved != s: return {'status':'approval_required'}
        self.approved=None
        tid=f'T{len(self.tickets)+1:03d}'
        self.tickets[tid]={'subject':s,'state':'open'}
        return {'status':'created','ticket_id':tid}
    def resource(self): return 'Read-only helpdesk policy search and ticket lookup; creation needs separate approval.'

def tokens(s):
    try:
        import tiktoken
        return len(tiktoken.get_encoding('cl100k_base').encode(s))
    except ImportError: return len(s.encode('utf-8')) # conservative byte budget, not provider count

def token_method():
    try: import tiktoken; return 'cl100k_base tokenizer (not Gemini tokenizer)'  # noqa: F401, I001
    except ImportError: return 'UTF-8 byte budget proxy (not exact tokens)'
class Memory:
    def __init__(self,budget=900,n=3):
        self.budget=budget; self.n=n; self.turns=[]; self.facts={}; self.summary=[]
    def context(self):
        return {'system':'Answer using approved policy context. Never authorize writes from memory.', 'schemas': 'search_kb(query); get_ticket(ticket_id); create_ticket(subject)', 'retrieved':'VPN and multi-factor authentication required.', 'facts':json.dumps(self.facts), 'summary':' '.join(self.summary), 'history':'\n'.join(self.turns)}
    def add(self,turn,facts=None):
        self.facts.update(facts or {}); self.turns.append(turn)
        while len(self.turns)>self.n:
            old=self.turns.pop(0); self.summary.append(old[:70])
        while self.size()>self.budget and self.summary: self.summary.pop(0)
        while self.size()>self.budget and self.turns: self.turns.pop(0)
        if self.size()>self.budget: raise ValueError('Fixed context exceeds budget')
    def size(self): return tokens(json.dumps(self.context(),ensure_ascii=False))
class ChromaMemory:
    def __init__(self,path):
        import chromadb
        self.client=chromadb.PersistentClient(path=str(path))
        self.collection=self.client.get_or_create_collection('helpdesk_facts',embedding_function=None)
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vectorizer=HashingVectorizer(n_features=512,alternate_sign=False,norm='l2')
    def close(self): self.client.close()  # release file handles (needed on Windows)
    def vector(self,text): return self.vectorizer.transform([text]).toarray()[0].tolist()
    def add(self,owner,key,fact): self.collection.upsert(ids=[owner+':'+key],documents=[fact],embeddings=[self.vector(fact)],metadatas=[{'owner':owner}])
    def recall(self,owner,query):
        if not self.collection.count(): return []
        return self.collection.query(query_embeddings=[self.vector(query)],n_results=1,where={'owner':owner})['documents'][0]

def route(q):
    return 'math' if re.search(r'\b\d+\s*[+*\-]\s*\d+\b',q) else 'researcher'
def worker(q,desk):
    if route(q)=='researcher': return desk.search_kb(q)
    m=re.search(r'(\d+)\s*([+*\-])\s*(\d+)',q); a,b=int(m[1]),int(m[3]); return {'answer':{'+':a+b,'-':a-b,'*':a*b}[m[2]]}
