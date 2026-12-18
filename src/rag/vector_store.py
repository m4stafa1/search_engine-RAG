from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


class ChromaVectorStore:
    """Local persistent ChromaDB vector index using SentenceTransformers."""

    def __init__(self, persist_dir: Path, collection_name: str, model_name: str):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.model_name = model_name
        self._model = None
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def rebuild(self, chunks: list[dict]) -> int:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [
            {
                "doc_id": c["doc_id"],
                "source": c["source"],
                "page": int(c.get("page", 1)),
                "chunk_id": c["chunk_id"],
            }
            for c in chunks
        ]
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        return len(chunks)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if self.collection.count() == 0:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=min(top_k, self.collection.count()))
        hits = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            hits.append({
                "chunk_id": cid,
                "doc_id": meta.get("doc_id", ""),
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page", 1),
                "text": text,
                "score": round(1.0 - float(dist), 4),
            })
        return hits
