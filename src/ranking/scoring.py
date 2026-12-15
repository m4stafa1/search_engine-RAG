import heapq
import math
from collections import Counter

from src.preprocessing.text import preprocess, tokenize


def extract_snippet(text: str, query_terms: list[str], max_len: int = 240) -> str:
    """Return a relevant snippet around the first matching query term."""
    if len(text) <= max_len:
        return text
    lower = text.lower()
    raw_terms = [t for t in query_terms if t]
    best_pos = 0
    for t in raw_terms:
        pos = lower.find(t[:4])  # prefix match handles stemmed forms
        if pos != -1:
            best_pos = max(0, pos - 60)
            break
    snippet = text[best_pos:best_pos + max_len].strip()
    if best_pos > 0:
        snippet = "..." + snippet
    if best_pos + max_len < len(text):
        snippet += "..."
    return snippet


def tfidf_cosine_lnc_ltc(query: str, index, top_k: int = 10) -> list[dict]:
    """
    Vector Space Model with SMART lnc.ltc weighting (Lecture 6):
    - Document: log tf (1 + log10(tf)), no idf, cosine L2 normalization
    - Query: log tf (1 + log10(tf)), idf (log10(N / df)), cosine L2 normalization
    - Top-K selection using a heap.
    """
    q_counts = Counter(preprocess(query))
    N = len(index.documents)
    if N == 0 or not q_counts:
        return []

    q_weights: dict[str, float] = {}
    for term, qtf in q_counts.items():
        df = index.get_df(term)
        if df > 0:
            w_tf = 1.0 + math.log10(qtf)
            w_idf = math.log10(N / df)
            q_weights[term] = w_tf * w_idf

    if not q_weights:
        return []

    q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0
    scores: Counter[int] = Counter()
    term_contribs: dict[int, dict[str, float]] = {}

    for term, qw in q_weights.items():
        qn = qw / q_norm
        for doc_int_id, tf in index.get_postings(term):
            d_tf = 1.0 + math.log10(tf)
            dn = d_tf / (index.doc_norms.get(doc_int_id, 1.0) or 1.0)
            contrib = qn * dn
            scores[doc_int_id] += contrib
            term_contribs.setdefault(doc_int_id, {})[term] = round(contrib, 4)

    top_docs = heapq.nlargest(top_k, scores.items(), key=lambda x: x[1])
    raw_q_tokens = tokenize(query)
    results = []
    for doc_int_id, score in top_docs:
        doc_id = index.id_to_doc[doc_int_id]
        rec = index.documents[doc_id]
        results.append({
            **rec,
            "score": round(score, 4),
            "snippet": extract_snippet(rec["text"], raw_q_tokens),
            "explanation": term_contribs.get(doc_int_id, {}),
        })
    return results


def bm25_search(query: str, index, top_k: int = 10, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    """Okapi BM25 ranked retrieval (additional feature)."""
    q_terms = preprocess(query)
    N = len(index.documents)
    if N == 0 or not q_terms:
        return []

    avgdl = sum(index.doc_lengths.values()) / N or 1.0
    scores: Counter[int] = Counter()
    term_contribs: dict[int, dict[str, float]] = {}

    for term in q_terms:
        df = index.get_df(term)
        if df == 0:
            continue
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
        for doc_int_id, tf in index.get_postings(term):
            dl = index.doc_lengths.get(doc_int_id, 0)
            denom = tf + k1 * (1.0 - b + b * dl / avgdl)
            contrib = idf * (tf * (k1 + 1.0)) / denom
            scores[doc_int_id] += contrib
            term_contribs.setdefault(doc_int_id, {})[term] = round(contrib, 4)

    top_docs = heapq.nlargest(top_k, scores.items(), key=lambda x: x[1])
    raw_q_tokens = tokenize(query)
    results = []
    for doc_int_id, score in top_docs:
        doc_id = index.id_to_doc[doc_int_id]
        rec = index.documents[doc_id]
        results.append({
            **rec,
            "score": round(score, 4),
            "snippet": extract_snippet(rec["text"], raw_q_tokens),
            "explanation": term_contribs.get(doc_int_id, {}),
        })
    return results
