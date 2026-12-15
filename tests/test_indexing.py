from src.indexing.inverted_index import InvertedIndex, soundex


def _sample_records():
    return [
        {"doc_id": "d1", "source": "a.txt", "page": 1, "text": "Information retrieval systems index documents."},
        {"doc_id": "d2", "source": "b.txt", "page": 1, "text": "Boolean retrieval uses an inverted index."},
        {"doc_id": "d3", "source": "c.txt", "page": 1, "text": "Ranked retrieval scores documents with TF-IDF."},
    ]


def test_inverted_index_build_and_postings():
    idx = InvertedIndex()
    idx.build(_sample_records())
    stats = idx.statistics()
    assert stats["documents"] == 3
    assert idx.get_df("retriev") == 3
    postings = idx.get_postings("index")
    doc_ids = [idx.id_to_doc[d] for d, _ in postings]
    assert doc_ids == ["d1", "d2"]


def test_soundex():
    assert soundex("Herman") == "H655"
    assert soundex("Hermann") == "H655"
