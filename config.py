from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
INDEX_STORE_DIR = DATA_DIR / "index_store"
INVERTED_INDEX_PATH = INDEX_STORE_DIR / "inverted_index.pkl"
CHROMA_DIR = INDEX_STORE_DIR / "chroma_db"
EVAL_QUERIES_PATH = DATA_DIR / "evaluation" / "queries.json"

# Ensure directories exist
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_STORE_DIR.mkdir(parents=True, exist_ok=True)
EVAL_QUERIES_PATH.parent.mkdir(parents=True, exist_ok=True)

# Classical IR settings
DEFAULT_TOP_K = 10

# RAG settings
CHUNK_SIZE = 600
CHUNK_OVERLAP = 120
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION = "ir_rag_chunks"
RRF_K = 60

# Optional LLM settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
