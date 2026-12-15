import streamlit as st
from pathlib import Path

import config
from src.ingestion.loaders import load_directory, SUPPORTED_EXTENSIONS
from src.indexing.inverted_index import InvertedIndex
from src.query_processing.boolean import boolean_search
from src.query_processing.phrase import phrase_search
from src.query_processing.tolerant import (
    spelling_suggestions,
    wildcard_search,
    soundex_search,
)
from src.ranking.scoring import tfidf_cosine_lnc_ltc, bm25_search
from src.evaluation.benchmark import run_benchmark
from src.rag.chunking import chunk_records
from src.rag.hybrid import ChunkKeywordIndex, hybrid_retrieve
from src.rag.generator import generate_rag_answer

st.set_page_config(page_title="IR & Hybrid RAG Search Engine", layout="wide")
st.title("Information Retrieval & Hybrid RAG Search Engine")


@st.cache_resource
def get_vector_store():
    from src.rag.vector_store import ChromaVectorStore
    return ChromaVectorStore(
        persist_dir=config.CHROMA_DIR,
        collection_name=config.CHROMA_COLLECTION,
        model_name=config.EMBEDDING_MODEL,
    )


def build_classical_ir():
    records = load_directory(config.DOCUMENTS_DIR)
    idx = InvertedIndex()
    idx.build(records)
    idx.save(config.INVERTED_INDEX_PATH)
    st.session_state["ir_index"] = idx
    st.session_state["records"] = records
    return idx, records


def get_ir_index() -> InvertedIndex:
    if "ir_index" not in st.session_state:
        if config.INVERTED_INDEX_PATH.exists():
            st.session_state["ir_index"] = InvertedIndex.load(config.INVERTED_INDEX_PATH)
        else:
            build_classical_ir()
    return st.session_state["ir_index"]


def build_rag_indexes(records: list[dict], chunk_size: int, overlap: int):
    chunks = chunk_records(records, chunk_size=chunk_size, overlap=overlap)
    kw_idx = ChunkKeywordIndex()
    kw_idx.build(chunks)
    vs = get_vector_store()
    vs.rebuild(chunks)
    st.session_state["chunk_kw_index"] = kw_idx
    st.session_state["rag_chunks_count"] = len(chunks)


tabs = st.tabs(["Search (IR)", "RAG Q&A", "Documents", "Index Inspector", "Evaluation"])

# --- TAB 1: CLASSICAL IR SEARCH (100% Offline, No LLM) ---
with tabs[0]:
    st.subheader("Classical Information Retrieval (Offline, No LLM)")
    ir_index = get_ir_index()
    col1, col2, col3 = st.columns([3, 1.5, 1])
    with col1:
        query = st.text_input("Enter your query", placeholder="e.g., inverted index, Stanford AND California, comp*")
    with col2:
        mode = st.selectbox(
            "Retrieval Mode",
            ["Ranked: TF-IDF (lnc.ltc)", "Ranked: BM25", "Boolean (AND/OR/NOT)", "Phrase (Positional)", "Wildcard (Permuterm)", "Soundex (Phonetic)"],
        )
    with col3:
        top_k = st.number_input("Top-K", min_value=1, max_value=50, value=config.DEFAULT_TOP_K)

    if st.button("Search", type="primary") and query.strip():
        if ir_index.statistics()["documents"] == 0:
            st.warning("No documents indexed yet. Upload files in the Documents tab.")
        elif mode == "Ranked: TF-IDF (lnc.ltc)":
            results = tfidf_cosine_lnc_ltc(query, ir_index, top_k=int(top_k))
            if not results:
                st.info("No matches found.")
                sugg = spelling_suggestions(query.split()[0], ir_index)
                if sugg:
                    st.write("Did you mean:", ", ".join(f"`{s}`" for s in sugg))
            for r in results:
                with st.expander(f"{r['source']} (Page {r['page']}) — Cosine Score: {r['score']}"):
                    st.write(r["snippet"])
                    st.caption(f"Term contributions: {r['explanation']}")
        elif mode == "Ranked: BM25":
            results = bm25_search(query, ir_index, top_k=int(top_k))
            if not results:
                st.info("No matches found.")
                sugg = spelling_suggestions(query.split()[0], ir_index)
                if sugg:
                    st.write("Did you mean:", ", ".join(f"`{s}`" for s in sugg))
            for r in results:
                with st.expander(f"{r['source']} (Page {r['page']}) — BM25 Score: {r['score']}"):
                    st.write(r["snippet"])
                    st.caption(f"Term contributions: {r['explanation']}")
        elif mode == "Boolean (AND/OR/NOT)":
            doc_ids = boolean_search(query, ir_index)
            st.write(f"Matched **{len(doc_ids)}** document(s):")
            for d in doc_ids[:int(top_k)]:
                rec = ir_index.documents[d]
                st.markdown(f"- **{rec['source']}** (Page {rec['page']}): {rec['text'][:220]}...")
        elif mode == "Phrase (Positional)":
            doc_ids = phrase_search(query, ir_index)
            st.write(f"Matched **{len(doc_ids)}** document(s) for exact phrase:")
            for d in doc_ids[:int(top_k)]:
                rec = ir_index.documents[d]
                st.markdown(f"- **{rec['source']}** (Page {rec['page']}): {rec['text'][:220]}...")
        elif mode == "Wildcard (Permuterm)":
            terms, doc_ids = wildcard_search(query, ir_index)
            st.write("Matched vocabulary terms:", ", ".join(f"`{t}`" for t in terms[:20]) or "None")
            for d in doc_ids[:int(top_k)]:
                rec = ir_index.documents[d]
                st.markdown(f"- **{rec['source']}** (Page {rec['page']}): {rec['text'][:220]}...")
        elif mode == "Soundex (Phonetic)":
            terms, doc_ids = soundex_search(query, ir_index)
            st.write("Phonetically similar terms:", ", ".join(f"`{t}`" for t in terms[:20]) or "None")
            for d in doc_ids[:int(top_k)]:
                rec = ir_index.documents[d]
                st.markdown(f"- **{rec['source']}** (Page {rec['page']}): {rec['text'][:220]}...")

# --- TAB 2: BONUS HYBRID RAG Q&A ---
with tabs[1]:
    st.subheader("Hybrid RAG Question Answering (BM25 + Semantic + RRF)")
    c1, c2, c3 = st.columns(3)
    with c1:
        chunk_size = st.number_input("Chunk Size (chars)", 200, 2000, config.CHUNK_SIZE, step=50)
    with c2:
        overlap = st.number_input("Chunk Overlap (chars)", 0, 500, config.CHUNK_OVERLAP, step=20)
    with c3:
        rag_k = st.number_input("Retrieved Chunks (Top-K)", 1, 15, 5)

    if st.button("Build / Rebuild RAG Vector Index"):
        records = load_directory(config.DOCUMENTS_DIR)
        if not records:
            st.warning("No documents found in data/documents.")
        else:
            with st.spinner("Chunking, encoding embeddings, and indexing into ChromaDB..."):
                build_rag_indexes(records, int(chunk_size), int(overlap))
            st.success(f"RAG index built with {st.session_state['rag_chunks_count']} chunks.")

    question = st.text_input("Ask a question about your uploaded documents")
    if st.button("Ask RAG", type="primary") and question.strip():
        if "chunk_kw_index" not in st.session_state:
            records = load_directory(config.DOCUMENTS_DIR)
            if records:
                with st.spinner("Initializing RAG index..."):
                    build_rag_indexes(records, int(chunk_size), int(overlap))
        if "chunk_kw_index" in st.session_state:
            vs = get_vector_store()
            retrieved = hybrid_retrieve(question, st.session_state["chunk_kw_index"], vs, top_k=int(rag_k), rrf_k=config.RRF_K)
            answer, citations = generate_rag_answer(question, retrieved)
            st.markdown("### Answer")
            st.write(answer)
            st.markdown("### Sources & Citations")
            for c in citations:
                with st.expander(f"[{c['ref']}] {c['source']} — Page {c['page']} (Chunk: {c['chunk_id']})"):
                    st.write(c["text"])

# --- TAB 3: DOCUMENTS ---
with tabs[2]:
    st.subheader("Manage Shared Document Collection")
    uploaded = st.file_uploader(
        "Upload PDF, TXT, DOCX, or HTML files",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    if uploaded:
        for f in uploaded:
            dest = config.DOCUMENTS_DIR / f.name
            dest.write_bytes(f.getvalue())
        st.success(f"Saved {len(uploaded)} file(s) to {config.DOCUMENTS_DIR}.")

    if st.button("Refresh / Re-index Classical IR"):
        idx, recs = build_classical_ir()
        st.success(f"Indexed {len(recs)} page/document records.")

    files = sorted(p.name for p in config.DOCUMENTS_DIR.iterdir() if p.is_file())
    st.write(f"**Current files ({len(files)}):**", files)

# --- TAB 4: INDEX INSPECTOR ---
with tabs[3]:
    st.subheader("Inverted Index Inspector")
    ir_index = get_ir_index()
    st.json(ir_index.statistics())
    lookup = st.text_input("Inspect stemmed term postings (e.g., retriev, index)")
    if lookup.strip():
        t = lookup.strip().lower()
        plist = ir_index.get_postings(t)
        st.write(f"**df({t})** = {ir_index.get_df(t)}")
        st.write("Postings `(doc_id, tf)`:", [(ir_index.id_to_doc[d], tf) for d, tf in plist[:25]])

# --- TAB 5: EVALUATION ---
with tabs[4]:
    st.subheader("IR Evaluation Benchmark")
    ir_index = get_ir_index()
    eval_k = st.number_input("Evaluation @K", min_value=1, max_value=20, value=5)
    if st.button("Run Benchmark"):
        report = run_benchmark(ir_index, config.EVAL_QUERIES_PATH, k=int(eval_k))
        if "error" in report:
            st.error(report["error"])
        else:
            st.write("### Summary")
            st.json(report["summary"])
            st.write("### Per-Query Results")
            st.dataframe(report["per_query"])
