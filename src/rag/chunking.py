def chunk_records(records: list[dict], chunk_size: int = 600, overlap: int = 120) -> list[dict]:
    """
    Split page-level document records into overlapping chunks while preserving
    document name (source), page number, and unique chunk_id.
    """
    chunk_size = max(1, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    chunks = []
    for rec in records:
        text = rec["text"]
        start = 0
        chunk_no = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "chunk_id": f"{rec['doc_id']}__c{chunk_no}",
                    "doc_id": rec["doc_id"],
                    "source": rec["source"],
                    "page": rec.get("page", 1),
                    "text": piece,
                })
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
            chunk_no += 1
    return chunks
