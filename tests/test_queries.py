from src.indexing.inverted_index import InvertedIndex
from src.query_processing.boolean import boolean_search
from src.query_processing.phrase import phrase_search
from src.query_processing.tolerant import (
    edit_distance,
    spelling_suggestions,
    wildcard_search,
    soundex_search,
)


def _build_test_index():
    idx = InvertedIndex()
    idx.build([
        {"doc_id": "d1", "source": "d1.txt", "page": 1, "text": "Stanford University is in California. Herman lives there."},
        {"doc_id": "d2", "source": "d2.txt", "page": 1, "text": "I went to university at Stanford. Hermann visited."},
        {"doc_id": "d3", "source": "d3.txt", "page": 1, "text": "Information retrieval and computer science."},
    ])
    return idx


def test_boolean_search():
    idx = _build_test_index()
    assert boolean_search("Stanford AND California", idx) == ["d1"]
    assert boolean_search("California OR science", idx) == ["d1", "d3"]
    assert boolean_search("Stanford AND NOT California", idx) == ["d2"]


def test_phrase_search():
    idx = _build_test_index()
    assert phrase_search("Stanford University", idx) == ["d1"]


def test_tolerant_retrieval():
    idx = _build_test_index()
    assert edit_distance("cats", "fast") == 3
    suggestions = spelling_suggestions("californa", idx)
    assert "california" in suggestions

    terms, docs = wildcard_search("comp*", idx)
    assert "computer" in terms
    assert docs == ["d3"]

    s_terms, s_docs = soundex_search("Herman", idx)
    assert set(s_terms) == {"herman", "hermann"}
    assert set(s_docs) == {"d1", "d2"}


def test_malformed_boolean_queries_return_empty():
    idx = _build_test_index()
    assert boolean_search("Stanford AND (", idx) == []
    assert boolean_search(")", idx) == []
    assert boolean_search("AND", idx) == []
    assert boolean_search("NOT", idx) == []
