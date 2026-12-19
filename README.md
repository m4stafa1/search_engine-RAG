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
| Topic | Algorithm / Technique |  Implementation |
|---|---|---|---|
| **Ingestion** | Page-aware PDF, DOCX, HTML, TXT extraction |  `src/ingestion/loaders.py` |
| **Text Preprocessing** | Lowercasing, accent normalization, regex tokenization, stop-word removal, **Porter Stemmer** | `src/preprocessing/text.py` |
| **Inverted Index** | Sorted `(term, docID)` construction, dictionary `df`, sorted postings `(docID, tf)`, $\sqrt{L}$ **skip pointers**, **positional index**, pickle persistence |  `src/indexing/inverted_index.py` |
| **Boolean & Phrase** | Shunting-yard parser (`AND`, `OR`, `NOT`, `()`), `df`-ordered `AND` optimization, skip-pointer merge, positional phrase verification |  `src/query_processing/boolean.py`, `src/query_processing/phrase.py` |
| **Tolerant Retrieval** | **Permuterm Index** (`*` wildcards), **Levenshtein Edit Distance** (DP) + **3-gram Jaccard** filtering, **Soundex** (phonetic) | | `src/query_processing/tolerant.py` |
| **Ranked Retrieval** | **Vector Space Model** (`lnc.ltc` TF-IDF + L2 cosine similarity + Top-$K$ heap) |  `src/ranking/scoring.py` |
| **Ranked Retrieval** | **Okapi BM25** | Additional Feature | `src/ranking/scoring.py` |
| **Evaluation** | Precision@K, Recall@K, F1, MAP, MRR | `src/evaluation/metrics.py`, `src/evaluation/benchmark.py` |

### Part 2:  Hybrid RAG System
| Component | Technique | Implementation |
|---|---|---|
| **Chunking** | Configurable overlapping character chunks preserving `source`, `page`, and `chunk_id` | `src/rag/chunking.py` |
| **Vector Indexing** | `sentence-transformers/all-MiniLM-L6-v2` + local persistent **ChromaDB** | `src/rag/vector_store.py` |
| **Hybrid Retrieval** | Independent chunk-level **BM25** + **Semantic** search fused via **Reciprocal Rank Fusion (RRF)** | `src/rag/hybrid.py` |
| **Answer Generation** | Context-only LLM prompt with `[n]` source & page citations + extractive fallback | `src/rag/generator.py` |


## Evaluation

Labeled queries and page-level ground truth live in `data/evaluation/queries.json`. Run the benchmark with:

```powershell
python -c "import config; from src.ingestion.loaders import load_directory; from src.indexing.inverted_index import InvertedIndex; from src.evaluation.benchmark import run_benchmark; idx = InvertedIndex(); idx.build(load_directory(config.DOCUMENTS_DIR)); print(run_benchmark(idx, config.EVAL_QUERIES_PATH)['summary'])"
```

The same benchmark is available in the **Evaluation** tab of the app.

## Running Tests

```powershell
python -m pytest -q
```
