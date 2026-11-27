import json

import rag


def test_cosine():
    assert rag.cosine([1, 0], [1, 0]) == 1
    assert rag.cosine([1, 0], [0, 1]) == 0
    assert rag.cosine([0, 0], [1, 1]) == 0


def test_documents():
    rag.prepare_docs()
    chunks = rag.load_chunks()
    assert len(chunks) == 20
    assert len({c["id"] for c in chunks}) == 20
    assert all(c["source"].endswith(".md") and c["section"] for c in chunks)


def test_cache():
    rag.OUT.mkdir(exist_ok=True)
    e = rag.Embedder(rag.SENTENCES, "local", "local")
    assert e.embed(rag.SENTENCES) == e.embed(rag.SENTENCES)
    assert len(e.embed(rag.SENTENCES)) == 20


def test_metadata_and_smoke():
    chunks = rag.load_chunks()
    e = rag.Embedder(
        rag.SENTENCES + ["refund", "reimbursement"] + [c["text"] for c in chunks],
        "local",
        "local",
    )
    r = rag.RAG(e, "local", 0.15, "unused")
    assert r.ingest(chunks) == 20
    assert all(
        h["department"] == "HR" for h in r.retrieve("annual leave", department="HR")
    )
    answer, ids, _ = r.answer("How many annual leave days are provided?")
    assert "18 days" in answer and "annual_leave:1" in ids
    for q, _, _ in rag.QUESTIONS[12:]:
        answer, ids, _ = r.answer(q)
        assert answer == rag.REFUSAL and not ids


def test_evaluation_output():
    items = json.loads((rag.OUT / "local_smoke_test.json").read_text())
    assert len(items) == 15 and sum(x["correct"] for x in items) >= 11
