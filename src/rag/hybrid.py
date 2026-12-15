from src.indexing.inverted_index import InvertedIndex
from src.ranking.scoring import bm25_search


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60, top_k: int = 5) -> list[dict]:
    """
    Combine multiple ranked chunk lists using Reciprocal Rank Fusion (RRF):
    RRF(c) = sum(1 / (k + rank(c)))
    """
    fused_scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunk_map[cid] = item

    ordered = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{**chunk_map[cid], "rrf_score": round(score, 6)} for cid, score in ordered]


class ChunkKeywordIndex:
    """Independent chunk-level BM25 index for Hybrid RAG."""

    def __init__(self):
        self.index = InvertedIndex()
        self.chunks_by_id: dict[str, dict] = {}

    def build(self, chunks: list[dict]) -> None:
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        # Map chunk_id -> doc_id for InvertedIndex reuse
        records = [
            {"doc_id": c["chunk_id"], "source": c["source"], "page": c["page"], "text": c["text"]}
            for c in chunks
        ]
        self.index.build(records)

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        hits = bm25_search(query, self.index, top_k=top_k)
        return [
            {
                "chunk_id": h["doc_id"],
                "doc_id": self.chunks_by_id[h["doc_id"]]["doc_id"],
                "source": h["source"],
                "page": h["page"],
                "text": h["text"],
                "score": h["score"],
            }
            for h in hits
        ]


def hybrid_retrieve(
    query: str,
    chunk_keyword_index: ChunkKeywordIndex,
    vector_store,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict]:
    kw_results = chunk_keyword_index.search(query, top_k=max(top_k * 3, 20))
    sem_results = vector_store.search(query, top_k=max(top_k * 3, 20))
    return reciprocal_rank_fusion([kw_results, sem_results], k=rrf_k, top_k=top_k)
