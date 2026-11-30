"""Day 13 retrieval evaluation, with optional real sentence-transformers reranker."""
import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
# Labelled independently of ranking, based on the Day 12 policy text.
LABELS=[
('How many annual leave days are provided?','annual_leave','18 days'),
('How many sick leave days are provided?','sick_leave','10 days'),
('How many days per week is remote work permitted?','remote_work','two days'),
('What is the deadline for travel reimbursement claims?','travel_expenses','30 calendar days'),
('When must new employees finish onboarding?','onboarding','10 working days'),
('What is the annual learning allowance?','training','12000'),
('What is the standard notice period?','notice_period','30 calendar days'),
('What are the core working hours?','attendance','10 AM to 4 PM'),
('What is the minimum account password length?','passwords','12 characters'),
('When must suspected phishing emails be reported?','incidents','one hour'),
('How often must work files be backed up?','backups','24 hours'),
('When is standard laptop replacement scheduled?','devices','four years'),
('What approval is needed to install software?','software','IT approval'),
('How long are routine service desk records retained?','retention','12 months'),
('Maximum duration of a meeting room reservation?','meeting_rooms','two hours'),
('Is multi-factor authentication mandatory for all accounts?','mfa','mandatory'),
('Where must visitors register?','visitor_access','reception'),
('What is required for access to restricted systems?','acceptable_use','written approval'),
('How frequently is security awareness training required?','security_training','12 months'),
('What is required for remote access to internal applications?','vpn','VPN and multi-factor authentication'),
('How far in advance must annual leave requests be submitted?','annual_leave','five working days'),
('When is a medical certificate required for sick leave?','sick_leave','more than two consecutive working days'),
('Who approves remote work?','remote_work','manager approval'),
('What documents must accompany travel reimbursement claims?','travel_expenses','itemized receipts and the approved travel request'),
('Where should employees record attendance?','attendance','HR portal'),
('Who handles deletion of service desk records?','retention','Authorized administrators'),
('Where are software requests submitted?','software','service desk'),
('What is the capital of Australia?',None,None),
('Who won the cricket world cup in 2011?',None,None),
('What is the recipe for chocolate cake?',None,None)]

def tokenize(t): return re.findall(r'\b\w+\b',t.lower())
def split_recursive(text, size=800, overlap=100):
    if len(text)<=size: return [text]
    result=[]; start=0
    while start<len(text):
        end=min(start+size,len(text))
        if end<len(text):
            for sep in ('\n\n','\n',' '):
                pos=text.rfind(sep,start+overlap+1,end)
                if pos>start+overlap: end=pos+len(sep); break
        result.append(text[start:end]);
        if end==len(text): break
        start=end-overlap
    return result

def chunks(method):
    out=[]
    for p in sorted((ROOT/'policies').glob('*.md')):
        text=p.read_text(encoding='utf-8').strip()
        parts=[text[i:i+500] for i in range(0,len(text),500)] if method=='fixed' else split_recursive(text)
        for i,t in enumerate(parts,1): out.append((f'{p.stem}:{i}',t))
    return out

class Index:
    def __init__(self,docs):
        self.docs=docs; self.texts=[t for _,t in docs]; self.ids=[i for i,_ in docs]
        self.vec=TfidfVectorizer(ngram_range=(1,2),stop_words='english').fit(self.texts)
        self.matrix=self.vec.transform(self.texts)
        self.tokens=[tokenize(t) for t in self.texts]; self.tf=[Counter(t) for t in self.tokens]; self.avg=np.mean([len(t) for t in self.tokens]); self.n=len(docs)
        try:
            from rank_bm25 import BM25Okapi
            self.bm=BM25Okapi(self.tokens)
        except ImportError: self.bm=None
    def dense(self,q): return (self.matrix@self.vec.transform([q]).T).toarray().ravel()
    def bm25(self,q):
        if self.bm is not None: return self.bm.get_scores(tokenize(q))
        scores=np.zeros(self.n)
        for term in tokenize(q):
            df=sum(term in tf for tf in self.tf); idf=math.log(1+(self.n-df+0.5)/(df+0.5))
            for i,tf in enumerate(self.tf):
                f=tf[term]; scores[i]+=idf*f*2.5/(f+1.5*(.25+.75*len(self.tokens[i])/self.avg))
        return scores
    def rank(self,q,mode,ce=None):
        d=self.dense(q); b=self.bm25(q) if mode!='vector' else None
        dr=np.argsort(-d,kind='stable'); ranks=dr
        if b is not None:
            br=np.argsort(-b,kind='stable'); fusion=np.zeros(self.n)
            for order in (dr,br):
                for pos,i in enumerate(order,1): fusion[i]+=1/(60+pos)
            ranks=np.argsort(-fusion,kind='stable')
        if mode=='rerank':
            top=ranks[:10]; scores=ce.predict([(q,self.texts[i]) for i in top]); ranks=np.r_[top[np.argsort(-np.asarray(scores),kind='stable')],ranks[10:]]
        return [(self.ids[i],self.texts[i],float(d[i])) for i in ranks]

def metrics(ranks,labels,k):
    hits=[]; rr=[]; precision=[]; recall=[]
    for rank,rel in zip(ranks,labels):
        if not rel: continue
        positions=[i+1 for i,x in enumerate(rank[:k]) if x in rel]
        hits.append(bool(positions)); rr.append(1/positions[0] if positions else 0)
        precision.append(len(positions)/k); recall.append(len(positions)/len(rel))
    return dict(hit=float(np.mean(hits)),mrr=float(np.mean(rr)),precision=float(np.mean(precision)),recall=float(np.mean(recall)))

def answer(rank,threshold=.15):
    # Extractive, not an LLM: select top ranked candidate passing cosine gate.
    for id,text,score in rank[:3]:
        if score>=threshold: return text.split('\n\n',1)[-1],id
    return "I don't know.",None

def evaluate(index,mode,ce=None):
    records=[]; times=[]
    for q,src,phrase in LABELS:
        t=time.perf_counter(); rank=index.rank(q,mode,ce); a,c=answer(rank); times.append((time.perf_counter()-t)*1000)
        relevant=[i for i in index.ids if src and i.startswith(src+':') and phrase.lower() in dict(index.docs)[i].lower()]
        ok=(c is None) if src is None else (c in relevant and phrase.lower() in a.lower())
        records.append(dict(question=q,source=src,expected=phrase,relevant=relevant,rank=[x[0] for x in rank[:5]],answer=a,citation=c,correct=ok))
    m=metrics([r['rank'] for r in records],[r['relevant'] for r in records],3)
    return records,dict(**m,answer_correct=sum(r['correct'] for r in records),refusals=sum(r['correct'] for r in records if r['source'] is None),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),api_cost_usd=0)

def main():
    global OUT
    p=argparse.ArgumentParser(); p.add_argument('--cross-encoder',action='store_true')
    p.add_argument('--out-dir',type=Path,default=OUT,help='write results here (default: day13/outputs)'); args=p.parse_args()
    OUT=args.out_dir; OUT.mkdir(parents=True,exist_ok=True)
    fixed=Index(chunks('fixed')); recursive=Index(chunks('recursive'))
    variants=[('v1_fixed',fixed,'vector',None),('v2_recursive',recursive,'vector',None),('v2_hybrid',recursive,'hybrid',None)]
    # Day 12 baseline corpus text: heading + body; TF-IDF vocabulary also includes sentence exercise.
    # Re-indexing here compares identical TF-IDF settings on the policy corpus only.
    if args.cross_encoder:
        from sentence_transformers import CrossEncoder
        ce=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); variants.append(('v2_rerank',recursive,'rerank',ce))
    allruns={}; summary={}
    for name,idx,mode,ce in variants: allruns[name],summary[name]=evaluate(idx,mode,ce)
    (OUT/'results.json').write_text(json.dumps(dict(summary=summary,runs=allruns),indent=2),encoding='utf-8')
    with (OUT/'labelled_queries.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['question','source','expected']); w.writerows(LABELS)
    def log(name,lines):
        text='\n'.join(lines)+'\n'; (OUT/(name+'.txt')).write_text(text,encoding='utf-8'); print(text)
    a=allruns['v1_fixed']; b=allruns['v2_recursive']; h=allruns['v2_hybrid']
    log('chunking',[f'Fixed 500 chars: {len(fixed.docs)} chunks',f'Recursive 800 / 100: {len(recursive.docs)} chunks',f'Max source length: {max(len(t) for t in fixed.texts)} chars','Top 3 results for five queries:']+[f'{i+1}. {x["question"]}\n fixed: {", ".join(x["rank"][:3])}\n recursive: {", ".join(y["rank"][:3])}' for i,(x,y) in enumerate(zip(a[:5],b[:5]))])
    log('hybrid',['BM25 implementation: '+('rank_bm25' if recursive.bm else 'local BM25 formula'),'RRF constant: 60','Cross-encoder: '+('executed' if args.cross_encoder else 'not executed (model unavailable in local run)'),'Top 3 before/after hybrid:']+[f'{i+1}. {x["question"]}\n vector: {", ".join(x["rank"][:3])}\n hybrid: {", ".join(y["rank"][:3])}' for i,(x,y) in enumerate(zip(b[:5],h[:5]))])
    lines=['Precision@5 and recall@5 (five labelled questions)']
    for i,r in enumerate(a[:5],1):
        m=len(set(r['rank'])&set(r['relevant'])); lines.extend([f'Q{i}: relevant={r["relevant"]}',f'  retrieved={", ".join(r["rank"])}',f'  P@5={m}/5={m/5:.2f}; R@5={m}/{len(r["relevant"])}={m/len(r["relevant"]):.2f}'])
    log('manual_metrics',lines)
    log('topk',['First 10 labelled queries:']+[f'k={k}: '+str(metrics([r['rank'] for r in a[:10]],[r['relevant'] for r in a[:10]],k)) for k in (3,5)])
    log('comparison',['30 questions: 27 answerable, 3 out of scope','Retrieval metrics use 27 answerable queries; answers use all 30.','Extractive answer phrase + correct citation; no external API charge.']+[f'{n}: hit@3={s["hit"]:.4f} MRR@3={s["mrr"]:.4f} P@3={s["precision"]:.4f} R@3={s["recall"]:.4f}\n answers={s["answer_correct"]}/30 refusals={s["refusals"]}/3 p50={s["p50_ms"]:.3f}ms p95={s["p95_ms"]:.3f}ms API=$0' for n,s in summary.items()])
    log('demo',['Hybrid extractive Q&A:']+[f'Q: {r["question"]}\nA: {r["answer"]}\nCitation: {r["citation"] or "none"} | {"PASS" if r["correct"] else "FAIL"}' for r in [h[0],h[9],h[-1]]])
if __name__=='__main__': main()
