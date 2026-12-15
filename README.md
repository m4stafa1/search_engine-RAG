# Information Retrieval & Hybrid RAG Search Engine

A beginner-friendly, unified Python + Streamlit application that implements **Classical Information Retrieval** (100% offline, no LLM required) alongside a **Bonus Hybrid RAG** pipeline sharing the same uploaded document collection.

## Quick Start

```powershell
cd ir_rag_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

To enable LLM answer generation in **RAG Q&A** (optional):
1. Copy `.env.example` to `.env`
2. Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` and `OPENAI_MODEL`)
3. If no key is set, the app safely falls back to displaying the top retrieved passages with citations.

## Algorithms & Where They Are Implemented

### Part 1: Classical Information Retrieval (No LLM)
| Topic | Algorithm / Technique | Classification | Implementation |
|---|---|---|---|
| **Ingestion** | Page-aware PDF, DOCX, HTML, TXT extraction | Lecture 3 | `src/ingestion/loaders.py` |
| **Text Preprocessing** | Lowercasing, accent normalization, regex tokenization, stop-word removal, **Porter Stemmer** | Lecture 3 | `src/preprocessing/text.py` |
| **Inverted Index** | Sorted `(term, docID)` construction, dictionary `df`, sorted postings `(docID, tf)`, $\sqrt{L}$ **skip pointers**, **positional index**, pickle persistence | Lectures 2 & 4 | `src/indexing/inverted_index.py` |
| **Boolean & Phrase** | Shunting-yard parser (`AND`, `OR`, `NOT`, `()`), `df`-ordered `AND` optimization, skip-pointer merge, positional phrase verification | Lectures 2 & 4 | `src/query_processing/boolean.py`, `src/query_processing/phrase.py` |
| **Tolerant Retrieval** | **Permuterm Index** (`*` wildcards), **Levenshtein Edit Distance** (DP) + **3-gram Jaccard** filtering, **Soundex** (phonetic) | Lecture 5 | `src/query_processing/tolerant.py` |
| **Ranked Retrieval** | **Vector Space Model** (`lnc.ltc` TF-IDF + L2 cosine similarity + Top-$K$ heap) | Lecture 6 | `src/ranking/scoring.py` |
| **Ranked Retrieval** | **Okapi BM25** | Additional Feature | `src/ranking/scoring.py` |
| **Evaluation** | Precision@K, Recall@K, F1, MAP, MRR | Lecture 1 | `src/evaluation/metrics.py`, `src/evaluation/benchmark.py` |

### Part 2: Bonus Hybrid RAG System
| Component | Technique | Implementation |
|---|---|---|
| **Chunking** | Configurable overlapping character chunks preserving `source`, `page`, and `chunk_id` | `src/rag/chunking.py` |
| **Vector Indexing** | `sentence-transformers/all-MiniLM-L6-v2` + local persistent **ChromaDB** | `src/rag/vector_store.py` |
| **Hybrid Retrieval** | Independent chunk-level **BM25** + **Semantic** search fused via **Reciprocal Rank Fusion (RRF)** | `src/rag/hybrid.py` |
| **Answer Generation** | Context-only LLM prompt with `[n]` source & page citations + extractive fallback | `src/rag/generator.py` |

## Running Tests

```powershell
python -m pytest -q
```
