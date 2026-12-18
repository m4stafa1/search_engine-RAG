import os
from src.rag.chunking import chunk_records
from src.rag.hybrid import reciprocal_rank_fusion
from src.rag.generator import generate_rag_answer


def test_chunking_preserves_metadata():
    records = [
        {"doc_id": "doc.pdf#p3", "source": "doc.pdf", "page": 3, "text": "A" * 1000}
    ]
    chunks = chunk_records(records, chunk_size=400, overlap=100)
    assert len(chunks) >= 3
    for c in chunks:
        assert c["source"] == "doc.pdf"
        assert c["page"] == 3
        assert c["chunk_id"].startswith("doc.pdf#p3__c")


def test_rrf_score_calculation():
    list1 = [{"chunk_id": "c1", "text": "a"}, {"chunk_id": "c2", "text": "b"}]
    list2 = [{"chunk_id": "c2", "text": "b"}, {"chunk_id": "c3", "text": "c"}]
    fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=3)
    # c2 appears in both lists (rank 2 and rank 1), so it must rank first
    assert fused[0]["chunk_id"] == "c2"
    expected_c2 = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert abs(fused[0]["rrf_score"] - round(expected_c2, 6)) < 1e-6


def test_rag_fallback_and_citations(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chunks = [
        {"chunk_id": "d1__c0", "source": "notes.pdf", "page": 2, "text": "Inverted index maps terms to postings."}
    ]
    answer, citations = generate_rag_answer("What is an inverted index?", chunks)
    assert "extractive fallback" in answer.lower()
    assert citations[0]["source"] == "notes.pdf"
    assert citations[0]["page"] == 2


def test_chunking_clamps_overlap_below_chunk_size():
    records = [{"doc_id": "d", "source": "d.txt", "page": 1, "text": "x" * 250}]
    chunks = chunk_records(records, chunk_size=100, overlap=500)
    assert all(0 < len(c["text"]) <= 100 for c in chunks)
    assert len(chunks) <= 200
