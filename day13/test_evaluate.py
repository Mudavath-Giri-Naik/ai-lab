from evaluate import LABELS, Index, answer, chunks, metrics, split_recursive


def test_chunking():
    assert len(chunks('fixed')) == len(chunks('recursive')) == 20
    text=' '.join(['sample']*400)
    parts=split_recursive(text)
    assert all(len(p)<=800 for p in parts)
    assert all(a[-100:]==b[:100] for a,b in zip(parts,parts[1:]))

def test_metrics():
    m=metrics([['b','a','c'],['x','y','z']],[['a'],['z']],2)
    assert m=={'hit':.5,'mrr':.25,'precision':.25,'recall':.5}

def test_labels():
    docs=dict(chunks('fixed'))
    assert len(LABELS)==30 and len(set(q for q,_,_ in LABELS))==30
    assert sum(s is None for _,s,_ in LABELS)==3
    assert all(p.lower() in docs[s+':1'].lower() for _,s,p in LABELS if s)

def test_hybrid():
    index=Index(chunks('recursive'))
    rank=index.rank('How many annual leave days are provided?','hybrid')
    assert len(rank)==20 and len(set(r[0] for r in rank))==20
    assert answer(rank)[1]=='annual_leave:1'

def test_refusal():
    index=Index(chunks('recursive'))
    for q in ['What is the capital of Australia?','What is the recipe for chocolate cake?']:
        assert answer(index.rank(q,'hybrid'))[1] is None
