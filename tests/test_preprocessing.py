from src.preprocessing.text import normalize_text, tokenize, stem_token, preprocess


def test_normalization_and_tokenization():
    assert normalize_text("Café Résumé") == "cafe resume"
    assert tokenize("Friends, Romans, and Countrymen!") == [
        "friends", "romans", "and", "countrymen"
    ]


def test_porter_stemming():
    assert stem_token("automate") == stem_token("automation")
    assert stem_token("caresses") == "caress"


def test_preprocess_consistency():
    doc_tokens = preprocess("Information Retrieval Systems are running fast.")
    query_tokens = preprocess("information retrieval system running")
    assert all(q in doc_tokens for q in query_tokens)
    assert "are" not in doc_tokens
