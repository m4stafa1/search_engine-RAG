import os


def generate_rag_answer(question: str, retrieved_chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Generate a grounded answer using ONLY the retrieved chunks, with [n] citations.
    Falls back safely to extractive passages if no API key is configured.
    """
    if not retrieved_chunks:
        return "I could not find relevant information in the uploaded documents.", []

    context_blocks = []
    citations = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("source", "Unknown")
        page = chunk.get("page", 1)
        context_blocks.append(f"[{i}] ({source}, Page {page}):\n{chunk['text']}")
        citations.append({
            "ref": i,
            "source": source,
            "page": page,
            "chunk_id": chunk.get("chunk_id", ""),
            "text": chunk["text"],
        })

    context = "\n\n".join(context_blocks)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

    if not api_key:
        excerpts = "\n\n".join(
            f"**[{c['ref']}] {c['source']} (Page {c['page']}):**\n{c['text']}"
            for c in citations
        )
        return (
            "No LLM API key is configured. Showing the top retrieved evidence passages (extractive fallback):\n\n"
            + excerpts,
            citations,
        )

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful academic assistant. Answer the question using ONLY the provided context. "
                        "If the answer is not in the context, say 'I cannot find the answer in the provided documents.' "
                        "Cite every claim using [1], [2], etc. matching the context numbers."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nContext:\n{context}",
                },
            ],
        )
        return response.choices[0].message.content, citations
    except Exception as exc:
        err = str(exc)
        if "insufficient_quota" in err or "429" in err or "credit" in err.lower():
            reason = "API quota exceeded"
        elif "api_key" in err.lower() or "401" in err:
            reason = "invalid API key"
        elif "connect" in err.lower() or "timeout" in err.lower():
            reason = "connection error"
        else:
            reason = type(exc).__name__
        return (
            f"LLM generation is unavailable ({reason}). "
            "Showing the top retrieved evidence passages (extractive fallback):\n\n"
            f"{context}",
            citations,
        )
