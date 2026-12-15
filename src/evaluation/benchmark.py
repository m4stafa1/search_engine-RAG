import json
from pathlib import Path

from src.evaluation.metrics import (
    average_precision,
    f1_score,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.ranking.scoring import bm25_search, tfidf_cosine_lnc_ltc


def run_benchmark(index, queries_path: Path, k: int = 5) -> dict:
    if not queries_path.exists():
        return {"error": "queries.json not found", "per_query": [], "summary": {}}

    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    methods = {
        "TF-IDF (lnc.ltc)": lambda q: [r["doc_id"] for r in tfidf_cosine_lnc_ltc(q, index, top_k=k)],
        "BM25": lambda q: [r["doc_id"] for r in bm25_search(q, index, top_k=k)],
    }

    summary = {}
    per_query = []
    for name, fn in methods.items():
        p_list, r_list, f1_list, ap_list, rr_list = [], [], [], [], []
        for item in queries:
            q = item["query"]
            rel = set(item.get("relevant_doc_ids", []))
            retrieved = fn(q)
            p = precision_at_k(retrieved, rel, k)
            r = recall_at_k(retrieved, rel, k)
            f1 = f1_score(p, r)
            ap = average_precision(retrieved, rel)
            rr = reciprocal_rank(retrieved, rel)
            p_list.append(p)
            r_list.append(r)
            f1_list.append(f1)
            ap_list.append(ap)
            rr_list.append(rr)
            per_query.append({
                "method": name,
                "query": q,
                f"P@{k}": round(p, 4),
                f"R@{k}": round(r, 4),
                "F1": round(f1, 4),
                "AP": round(ap, 4),
                "RR": round(rr, 4),
            })
        n = max(1, len(queries))
        summary[name] = {
            f"Mean P@{k}": round(sum(p_list) / n, 4),
            f"Mean R@{k}": round(sum(r_list) / n, 4),
            "Mean F1": round(sum(f1_list) / n, 4),
            "MAP": round(sum(ap_list) / n, 4),
            "MRR": round(sum(rr_list) / n, 4),
        }
    return {"summary": summary, "per_query": per_query}
