from src.indexing.inverted_index import InvertedIndex
from src.ranking.scoring import tfidf_cosine_lnc_ltc, bm25_search


def test_tfidf_and_bm25_ranking():
    idx = InvertedIndex()
    idx.build([
        {"doc_id": "d1", "source": "a.txt", "page": 1, "text": "information retrieval and search engines"},
        {"doc_id": "d2", "source": "b.txt", "page": 1, "text": "information retrieval information retrieval ranking"},
        {"doc_id": "d3", "source": "c.txt", "page": 1, "text": "cooking recipes and baking"},
    ])
    tfidf_res = tfidf_cosine_lnc_ltc("information retrieval", idx, top_k=2)
    assert len(tfidf_res) == 2
    assert tfidf_res[0]["doc_id"] == "d2"
    assert 0.0 < tfidf_res[0]["score"] <= 1.0001
    assert "explanation" in tfidf_res[0]

    bm25_res = bm25_search("information retrieval", idx, top_k=2)
    assert len(bm25_res) == 2
    assert bm25_res[0]["doc_id"] == "d2"
