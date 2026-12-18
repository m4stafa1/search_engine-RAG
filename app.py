import hashlib
import html
import json
import re
from pathlib import Path

import streamlit as st

import config
from src.ingestion.loaders import SUPPORTED_EXTENSIONS, load_directory
from src.indexing.inverted_index import InvertedIndex
from src.query_processing.boolean import boolean_search
from src.query_processing.phrase import phrase_search
from src.query_processing.tolerant import (
    soundex_search,
    spelling_suggestions,
    wildcard_search,
)
from src.ranking.scoring import bm25_search, tfidf_cosine_lnc_ltc
from src.evaluation.benchmark import run_benchmark
from src.rag.chunking import chunk_records
from src.rag.hybrid import ChunkKeywordIndex, hybrid_retrieve
from src.rag.generator import generate_rag_answer

st.set_page_config(
    page_title="NEXUS · IR & Hybrid RAG Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INDEX_FINGERPRINT_PATH = config.INDEX_STORE_DIR / "index_fingerprint.txt"
RAG_META_PATH = config.INDEX_STORE_DIR / "rag_meta.json"

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=Cairo:wght@500;700&display=swap');

:root {
  --bg: #070b16;
  --panel: rgba(16, 23, 44, 0.72);
  --panel-2: rgba(12, 18, 36, 0.86);
  --border: rgba(126, 148, 255, 0.16);
  --border-strong: rgba(126, 148, 255, 0.34);
  --text: #e9eefc;
  --muted: #8d99ba;
  --accent: #6d8bff;
  --accent-2: #22d3ee;
  --violet: #a855f7;
  --pink: #f472b6;
  --ok: #34d399;
  --warn: #fbbf24;
}

html, body, .stApp, [class*="st-"], [class*="css"] {
  font-family: 'Inter', 'Segoe UI', Tahoma, sans-serif;
}

.stApp {
  background:
    radial-gradient(1100px 560px at 88% -12%, rgba(109, 139, 255, 0.20), transparent 62%),
    radial-gradient(900px 520px at -8% 4%, rgba(168, 85, 247, 0.16), transparent 58%),
    radial-gradient(700px 520px at 50% 110%, rgba(34, 211, 238, 0.08), transparent 60%),
    var(--bg);
  color: var(--text);
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none; }

.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1280px;
  padding-top: 1.4rem;
  padding-bottom: 4rem;
}

/* ---------- Hero ---------- */
.hero {
  position: relative;
  overflow: hidden;
  padding: 34px 38px 30px;
  border-radius: 24px;
  border: 1px solid var(--border);
  background:
    linear-gradient(135deg, rgba(23, 32, 68, 0.92), rgba(12, 17, 36, 0.92));
  box-shadow: 0 30px 80px rgba(2, 6, 18, 0.55), inset 0 1px 0 rgba(255,255,255,0.05);
  margin-bottom: 22px;
}
.hero::before {
  content: "";
  position: absolute;
  width: 420px; height: 420px;
  right: -120px; top: -180px;
  background: radial-gradient(circle, rgba(109,139,255,0.4), transparent 65%);
  filter: blur(10px);
  pointer-events: none;
}
.hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background-image: linear-gradient(rgba(130,150,255,0.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(130,150,255,0.05) 1px, transparent 1px);
  background-size: 42px 42px;
  mask-image: radial-gradient(circle at 80% 10%, rgba(0,0,0,0.8), transparent 65%);
  pointer-events: none;
}
.hero-tag {
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 0.72rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase;
  color: #a5b4fc;
  padding: 6px 12px; border-radius: 999px;
  border: 1px solid rgba(129, 140, 248, 0.35);
  background: rgba(99, 102, 241, 0.12);
  margin-bottom: 16px;
}
.hero h1 {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: clamp(2rem, 4vw, 3.1rem);
  font-weight: 700;
  line-height: 1.08;
  margin: 0 0 12px;
  letter-spacing: -0.02em;
  color: #f4f7ff;
}
.hero h1 .grad {
  background: linear-gradient(100deg, #7c9bff 0%, #22d3ee 45%, #c084fc 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-en { color: #b6c2e0; font-size: 0.98rem; line-height: 1.6; max-width: 780px; margin: 0 0 8px; }
.hero-ar {
  font-family: 'Cairo', Tahoma, sans-serif;
  color: #8fa0c9; font-size: 0.95rem; line-height: 1.9; margin: 0 0 18px;
}
.hero-badges { display: flex; flex-wrap: wrap; gap: 8px; }
.hero-badge {
  font-size: 0.75rem; font-weight: 500;
  padding: 6px 12px; border-radius: 999px;
  color: #cdd7f5;
  background: rgba(255,255,255,0.045);
  border: 1px solid rgba(255,255,255,0.09);
}
.hero-badge b { color: #93c5fd; font-weight: 600; }

/* ---------- KPI cards ---------- */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 14px;
  margin: 4px 0 22px;
}
.kpi {
  position: relative;
  padding: 16px 18px;
  border-radius: 16px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(21, 30, 58, 0.78), rgba(11, 16, 32, 0.78));
  box-shadow: 0 14px 34px rgba(2, 6, 18, 0.35);
  transition: transform .2s ease, border-color .2s ease;
}
.kpi:hover { transform: translateY(-2px); border-color: var(--border-strong); }
.kpi-ico {
  width: 34px; height: 34px; border-radius: 10px;
  display: inline-flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, rgba(109,139,255,0.22), rgba(168,85,247,0.22));
  border: 1px solid rgba(129,140,248,0.3);
  margin-bottom: 10px;
}
.kpi-ico svg { width: 17px; height: 17px; stroke: #a5b4fc; fill: none; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.kpi-val {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em;
  color: #f5f8ff; line-height: 1.1;
}
.kpi-lbl { font-size: 0.78rem; color: #9aa7c9; margin-top: 4px; font-weight: 500; }
.kpi-sub { font-size: 0.7rem; color: #6f7da0; margin-top: 2px; }

/* ---------- Section headers ---------- */
.sec-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.05rem; font-weight: 600; color: #eef2ff;
  display: flex; align-items: center; gap: 10px;
  margin: 6px 0 12px;
}
.sec-title::before {
  content: ""; width: 4px; height: 18px; border-radius: 4px;
  background: linear-gradient(180deg, var(--accent), var(--violet));
}
.sec-sub { color: var(--muted); font-size: 0.85rem; margin: -6px 0 14px; }

/* ---------- Tabs ---------- */
.stTabs [role="tablist"] {
  display: flex;
  gap: 6px;
  background: rgba(12, 18, 36, 0.72);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 6px;
  margin-bottom: 18px;
  width: 100%;
  overflow-x: auto;
  box-shadow: none !important;
  border-bottom: 1px solid var(--border) !important;
}
.stTabs [data-testid="stTab"] {
  height: 42px;
  padding: 0 18px;
  border-radius: 11px;
  background: transparent;
  color: #93a0c2 !important;
  font-weight: 600;
  font-size: 0.88rem;
  border: none !important;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  cursor: pointer;
  transition: all .16s ease;
}
.stTabs [data-testid="stTab"] p { color: inherit !important; font-weight: 600 !important; font-size: 0.88rem; }
.stTabs [data-testid="stTab"]:hover { color: #dfe7ff !important; background: rgba(255,255,255,0.04); }
.stTabs [data-testid="stTab"][aria-selected="true"] {
  background: linear-gradient(135deg, rgba(109,139,255,0.92), rgba(139,92,246,0.92)) !important;
  color: #fff !important;
  box-shadow: 0 8px 22px rgba(109, 139, 255, 0.32);
}
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: #fff !important; }

/* ---------- Inputs ---------- */
.stTextInput label, .stNumberInput label, .stSelectbox label,
.stMultiSelect label, .stFileUploader label, .stButtonGroup label, [data-testid="stWidgetLabel"] {
  color: #aab6d6 !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  letter-spacing: 0.01em;
}
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
.stSelectbox .react-aria-ComboBox > div[role="group"], .stTextArea textarea {
  background: rgba(9, 14, 28, 0.82) !important;
  border: 1px solid rgba(126, 148, 255, 0.2) !important;
  border-radius: 12px !important;
  color: #eaf0ff !important;
  box-shadow: none !important;
  transition: border-color .15s ease, box-shadow .15s ease;
}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within,
.stSelectbox .react-aria-ComboBox > div[role="group"]:focus-within {
  border-color: rgba(125, 155, 255, 0.85) !important;
  box-shadow: 0 0 0 3px rgba(109, 139, 255, 0.18) !important;
}
[data-testid="stTextInputRootElement"] input, [data-testid="stNumberInputField"] input,
input[data-testid="stTextInputField"], input[data-testid="stNumberInputField"],
.stSelectbox input[role="combobox"] {
  background: transparent !important;
  color: #eef2ff !important;
  caret-color: #7c9bff;
  border: none !important;
  outline: none !important;
}
input[data-testid="stTextInputField"]::placeholder, textarea::placeholder { color: #5f6c8f !important; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {
  background: rgba(109, 139, 255, 0.12) !important;
  color: #c7d2fe !important;
  border-radius: 8px !important;
}
[data-testid="stNumberInputStepUp"]:hover, [data-testid="stNumberInputStepDown"]:hover {
  background: rgba(109, 139, 255, 0.28) !important;
}
[role="listbox"] { background: #0d1428 !important; border: 1px solid var(--border) !important; border-radius: 12px !important; }
[role="option"] { color: #dbe3fa !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: rgba(109, 139, 255, 0.18) !important; color: #fff !important; }

/* Pills */
[data-testid="stButtonGroup"] button[data-variant="pills"], [data-testid="stPills"] button {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid rgba(126,148,255,0.2) !important;
  color: #b9c5e6 !important;
  border-radius: 999px !important;
  font-size: 0.78rem !important;
  padding: 4px 14px !important;
  min-height: 30px;
  transition: all .15s ease;
  box-shadow: none !important;
}
[data-testid="stButtonGroup"] button[data-variant="pills"] p { color: inherit !important; font-size: 0.78rem !important; font-weight: 500 !important; }
[data-testid="stButtonGroup"] button[data-variant="pills"]:hover { border-color: rgba(125,155,255,0.6) !important; color: #fff !important; }
[data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] {
  background: linear-gradient(135deg, rgba(109,139,255,0.88), rgba(168,85,247,0.88)) !important;
  color: #fff !important;
  border-color: transparent !important;
  box-shadow: 0 6px 16px rgba(109,139,255,0.3) !important;
}

/* ---------- Buttons ---------- */
.stButton > button, [data-testid="stButton"] > button, [data-testid="stDownloadButton"] > button {
  background: linear-gradient(135deg, #5b7cff, #8b5cf6) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  padding: 0.55rem 1.15rem !important;
  box-shadow: 0 10px 26px rgba(91, 124, 255, 0.28);
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}
.stButton > button:hover, [data-testid="stButton"] > button:hover, [data-testid="stDownloadButton"] > button:hover {
  transform: translateY(-1px);
  filter: brightness(1.08);
  box-shadow: 0 14px 34px rgba(139, 92, 246, 0.4);
}
.stButton > button:active, [data-testid="stButton"] > button:active { transform: translateY(0); }
.stButton > button p, [data-testid="stButton"] > button p { font-weight: 600 !important; font-size: 0.88rem; color: #fff !important; }

/* ---------- Containers / alerts / expanders ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(160deg, rgba(18, 26, 52, 0.78), rgba(10, 15, 30, 0.82));
  border: 1px solid var(--border) !important;
  border-radius: 18px !important;
  padding: 6px 6px;
}
[data-testid="stAlert"] {
  border-radius: 14px !important;
  border: 1px solid var(--border) !important;
  background: rgba(17, 25, 48, 0.85) !important;
  color: #dbe4fb !important;
}
[data-testid="stExpander"] {
  background: rgba(14, 20, 40, 0.7);
  border: 1px solid var(--border);
  border-radius: 14px;
  margin-bottom: 8px;
}
[data-testid="stExpander"] summary { color: #dfe7ff !important; }
[data-testid="stFileUploaderDropzone"] {
  background: rgba(11, 17, 34, 0.7) !important;
  border: 1px dashed rgba(126, 148, 255, 0.35) !important;
  border-radius: 16px !important;
}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small { color: #aab6d6 !important; }
hr { border-color: rgba(126, 148, 255, 0.12) !important; }

/* ---------- Result cards ---------- */
.result-card {
  position: relative;
  padding: 18px 20px 16px;
  border-radius: 16px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(20, 28, 56, 0.82), rgba(10, 15, 30, 0.85));
  box-shadow: 0 16px 38px rgba(2, 6, 18, 0.35);
  margin-bottom: 12px;
  animation: rise .28s ease both;
}
.result-card:hover { border-color: var(--border-strong); }
@keyframes rise {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
.result-head { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.rank-badge {
  flex: 0 0 auto;
  width: 34px; height: 34px; border-radius: 10px;
  display: inline-flex; align-items: center; justify-content: center;
  font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 0.85rem;
  color: #fff;
  background: linear-gradient(135deg, #5b7cff, #a855f7);
  box-shadow: 0 6px 16px rgba(109, 139, 255, 0.35);
}
.result-meta { min-width: 0; flex: 1; }
.result-source {
  font-weight: 600; color: #eef2ff; font-size: 0.92rem;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.result-sub { font-size: 0.74rem; color: #7c89ad; margin-top: 2px; }
.score-pill {
  flex: 0 0 auto;
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.82rem; font-weight: 600;
  color: #a5f3fc;
  padding: 5px 11px; border-radius: 999px;
  background: rgba(34, 211, 238, 0.1);
  border: 1px solid rgba(34, 211, 238, 0.28);
}
.score-track {
  height: 4px; border-radius: 4px;
  background: rgba(255,255,255,0.06);
  overflow: hidden;
  margin-bottom: 12px;
}
.score-fill {
  height: 100%; border-radius: 4px;
  background: linear-gradient(90deg, #22d3ee, #6d8bff, #a855f7);
  box-shadow: 0 0 12px rgba(109, 139, 255, 0.6);
  animation: grow .6s cubic-bezier(.22,.8,.3,1) both;
}
@keyframes grow { from { width: 0 !important; } }
.snippet { color: #c3cde8; font-size: 0.88rem; line-height: 1.68; margin: 0 0 12px; }
.snippet mark, .text-block mark {
  background: rgba(250, 204, 21, 0.18);
  color: #fde68a;
  padding: 1px 4px; border-radius: 4px;
  border-bottom: 1px solid rgba(250, 204, 21, 0.45);
}
.contribs { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.contrib-label { font-size: 0.7rem; color: #6f7da0; text-transform: uppercase; letter-spacing: 0.08em; margin-right: 2px; }
.contrib-chip {
  font-size: 0.74rem; color: #b9c5e6;
  padding: 3px 9px; border-radius: 8px;
  background: rgba(109, 139, 255, 0.1);
  border: 1px solid rgba(109, 139, 255, 0.2);
}
.contrib-chip b { color: #93c5fd; font-weight: 600; font-family: 'Space Grotesk', sans-serif; }
.term-chip {
  display: inline-block; font-family: 'Space Grotesk', monospace;
  font-size: 0.78rem; color: #c4b5fd;
  padding: 3px 9px; margin: 2px 4px 2px 0; border-radius: 8px;
  background: rgba(168, 85, 247, 0.12);
  border: 1px solid rgba(168, 85, 247, 0.28);
}
.empty-state {
  padding: 30px 24px; text-align: center;
  border-radius: 16px; border: 1px dashed rgba(126, 148, 255, 0.25);
  background: rgba(12, 18, 36, 0.5);
  color: #8d99ba; font-size: 0.9rem;
}
.empty-state b { color: #c7d2fe; }
.hint-row { color: #7c89ad; font-size: 0.78rem; margin: -4px 0 12px; }
.hint-row code {
  color: #a5b4fc; background: rgba(99, 102, 241, 0.12);
  padding: 1px 6px; border-radius: 5px; border: 1px solid rgba(129,140,248,0.2);
}

/* ---------- RAG citation details ---------- */
details.citation {
  border: 1px solid var(--border);
  border-radius: 14px;
  background: linear-gradient(160deg, rgba(20, 28, 56, 0.78), rgba(10, 15, 30, 0.82));
  margin-bottom: 10px;
  overflow: hidden;
}
details.citation summary {
  cursor: pointer;
  padding: 12px 16px;
  font-weight: 600; font-size: 0.86rem; color: #dfe7ff;
  list-style: none;
}
details.citation summary::-webkit-details-marker { display: none; }
details.citation summary:hover { background: rgba(109, 139, 255, 0.07); }
details.citation .cite-body { padding: 0 16px 14px; color: #c3cde8; font-size: 0.86rem; line-height: 1.7; white-space: pre-wrap; border-top: 1px solid rgba(126,148,255,0.1); padding-top: 12px; }
.cite-ref { color: #93c5fd; font-family: 'Space Grotesk', sans-serif; }

/* ---------- File cards ---------- */
.file-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; margin-top: 8px; }
.file-card {
  display: flex; gap: 12px; align-items: center;
  padding: 14px 16px; border-radius: 14px;
  border: 1px solid var(--border);
  background: rgba(15, 22, 44, 0.72);
}
.file-ext {
  flex: 0 0 auto;
  width: 42px; height: 42px; border-radius: 11px;
  display: inline-flex; align-items: center; justify-content: center;
  font-family: 'Space Grotesk', sans-serif; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.04em;
  color: #fff;
}
.ext-pdf { background: linear-gradient(135deg, #ef4444, #f97316); }
.ext-docx { background: linear-gradient(135deg, #3b82f6, #6366f1); }
.ext-txt, .ext-html, .ext-htm { background: linear-gradient(135deg, #10b981, #22d3ee); }
.file-name { color: #e7ecfb; font-size: 0.84rem; font-weight: 600; word-break: break-all; line-height: 1.35; }
.file-meta { color: #7c89ad; font-size: 0.72rem; margin-top: 3px; }

/* ---------- Evaluation metric cards ---------- */
.method-card {
  padding: 20px 22px; border-radius: 18px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(21, 30, 60, 0.82), rgba(10, 15, 30, 0.86));
  box-shadow: 0 16px 38px rgba(2, 6, 18, 0.32);
  margin-bottom: 14px;
}
.method-title { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
.method-name { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 1rem; color: #eef2ff; }
.method-tag { font-size: 0.7rem; font-weight: 600; color: #a5f3fc; padding: 4px 10px; border-radius: 999px; background: rgba(34,211,238,0.1); border: 1px solid rgba(34,211,238,0.25); }
.metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 10px; }
.metric-box { padding: 10px 12px; border-radius: 11px; background: rgba(255,255,255,0.03); border: 1px solid rgba(126,148,255,0.1); }
.metric-name { font-size: 0.68rem; color: #8391b4; text-transform: uppercase; letter-spacing: 0.06em; }
.metric-val { font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 700; color: #f1f5ff; margin: 3px 0 6px; }
.metric-bar { height: 3px; border-radius: 3px; background: rgba(255,255,255,0.06); overflow: hidden; }
.metric-bar > div { height: 100%; border-radius: 3px; background: linear-gradient(90deg, #22d3ee, #6d8bff, #a855f7); }

/* ---------- Dataframe ---------- */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border);
  border-radius: 14px;
  overflow: hidden;
}
[data-testid="stDataFrame"] > div { background: rgba(13, 19, 40, 0.75); }
pre, code { font-family: 'JetBrains Mono', 'Consolas', monospace !important; }

/* ---------- Postings table ---------- */
.post-table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.84rem; }
.post-table th { text-align: left; color: #8391b4; font-weight: 500; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; padding: 8px 12px; border-bottom: 1px solid var(--border); }
.post-table td { padding: 9px 12px; color: #cdd7f5; border-bottom: 1px solid rgba(126, 148, 255, 0.08); }
.post-table tr:hover td { background: rgba(109, 139, 255, 0.05); }
.tf-pill { display: inline-block; min-width: 26px; text-align: center; font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 0.74rem; color: #a5f3fc; padding: 2px 8px; border-radius: 999px; background: rgba(34,211,238,0.1); border: 1px solid rgba(34,211,238,0.25); }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def docs_fingerprint() -> str:
    h = hashlib.sha1()
    for path in sorted(config.DOCUMENTS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            stat = path.stat()
            h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return h.hexdigest()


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
    INDEX_FINGERPRINT_PATH.write_text(docs_fingerprint(), encoding="utf-8")
    st.session_state["ir_index"] = idx
    st.session_state["records"] = records
    return idx, records


def get_ir_index() -> InvertedIndex:
    if "ir_index" not in st.session_state:
        current_fp = docs_fingerprint()
        loaded = False
        if config.INVERTED_INDEX_PATH.exists() and INDEX_FINGERPRINT_PATH.exists():
            try:
                if INDEX_FINGERPRINT_PATH.read_text(encoding="utf-8").strip() == current_fp:
                    st.session_state["ir_index"] = InvertedIndex.load(config.INVERTED_INDEX_PATH)
                    loaded = True
            except Exception:
                loaded = False
        if not loaded:
            build_classical_ir()
    return st.session_state["ir_index"]


def reset_after_corpus_change() -> None:
    for key in ("ir_result", "rag_answer", "eval_report", "rag_sig"):
        st.session_state.pop(key, None)
    if RAG_META_PATH.exists():
        try:
            RAG_META_PATH.unlink()
        except OSError:
            pass


def rag_signature(chunk_size: int, overlap: int) -> str:
    return f"{docs_fingerprint()}::{chunk_size}::{overlap}"


def build_rag_indexes(records: list[dict], chunk_size: int, overlap: int, force: bool = False):
    chunks = chunk_records(records, chunk_size=chunk_size, overlap=overlap)
    kw_idx = ChunkKeywordIndex()
    kw_idx.build(chunks)
    vs = get_vector_store()
    sig = rag_signature(chunk_size, overlap)
    reused = False
    if not force and RAG_META_PATH.exists():
        try:
            meta = json.loads(RAG_META_PATH.read_text(encoding="utf-8"))
            if meta.get("signature") == sig and vs.collection.count() == len(chunks):
                reused = True
        except Exception:
            reused = False
    if not reused:
        vs.rebuild(chunks)
        RAG_META_PATH.write_text(
            json.dumps({"signature": sig, "chunks": len(chunks)}), encoding="utf-8"
        )
    st.session_state["chunk_kw_index"] = kw_idx
    st.session_state["rag_chunks_count"] = len(chunks)
    st.session_state["rag_sig"] = sig
    return len(chunks), reused


def esc(value) -> str:
    return html.escape(str(value), quote=False)


def highlight(text: str, terms: list[str]) -> str:
    escaped = esc(text)
    clean = sorted({t for t in terms if len(t) >= 2}, key=len, reverse=True)
    if not clean:
        return escaped
    pattern = "|".join(re.escape(t) for t in clean)
    return re.sub(f"({pattern})", r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)


def fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


def render_kpi_grid(items: list[tuple[str, str, str, str]]) -> None:
    cards = []
    for icon, value, label, sub in items:
        cards.append(
            f"""<div class="kpi">
  <div class="kpi-ico">{icon}</div>
  <div class="kpi-val">{value}</div>
  <div class="kpi-lbl">{label}</div>
  <div class="kpi-sub">{sub}</div>
</div>"""
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


ICON_PAGES = '<svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h5"/></svg>'
ICON_FILES = '<svg viewBox="0 0 24 24"><path d="M4 4h6l2 2h8v12H4z"/></svg>'
ICON_VOCAB = '<svg viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h10"/></svg>'
ICON_POSTINGS = '<svg viewBox="0 0 24 24"><path d="M7 7h13M7 12h13M7 17h13"/><circle cx="3.5" cy="7" r="1"/><circle cx="3.5" cy="12" r="1"/><circle cx="3.5" cy="17" r="1"/></svg>'
ICON_AVG = '<svg viewBox="0 0 24 24"><path d="M3 17l5-6 4 4 5-8 4 5"/></svg>'
ICON_SURF = '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>'
ICON_CHUNKS = '<svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>'


def render_doc_card(rank: int, doc_id: str, rec: dict, query_terms: list[str], matched: str = "") -> str:
    snippet = rec["text"].replace("\n", " ")
    if len(snippet) > 320:
        snippet = snippet[:320].rstrip() + "…"
    matched_html = f'<div class="contribs" style="margin-top:8px"><span class="contrib-label">matched</span>{matched}</div>' if matched else ""
    return f"""<div class="result-card">
  <div class="result-head">
    <div class="rank-badge">{rank}</div>
    <div class="result-meta">
      <div class="result-source">{esc(rec['source'])}</div>
      <div class="result-sub">Page {rec.get('page', 1)} · {esc(doc_id)}</div>
    </div>
  </div>
  <p class="snippet">{highlight(snippet, query_terms)}</p>
  {matched_html}
</div>"""


def render_empty(message: str) -> None:
    st.markdown(f'<div class="empty-state">{message}</div>', unsafe_allow_html=True)


def render_ranked_results(results: list[dict], score_label: str, query_terms: list[str], extra_chips: str = "") -> None:
    max_score = max((r["score"] for r in results), default=1.0) or 1.0
    cards = []
    for rank, r in enumerate(results, start=1):
        pct = max(4.0, min(100.0, (r["score"] / max_score) * 100.0))
        contribs = "".join(
            f'<span class="contrib-chip">{esc(term)} <b>{val:.3f}</b></span>'
            for term, val in sorted(r.get("explanation", {}).items(), key=lambda kv: -kv[1])[:8]
        )
        contrib_html = (
            f'<div class="contribs"><span class="contrib-label">term contributions</span>{contribs}</div>'
            if contribs
            else ""
        )
        snippet = r["snippet"].replace("\n", " ")
        cards.append(
            f"""<div class="result-card">
  <div class="result-head">
    <div class="rank-badge">{rank}</div>
    <div class="result-meta">
      <div class="result-source">{esc(r['source'])}</div>
      <div class="result-sub">Page {r.get('page', 1)} · {esc(r['doc_id'])}</div>
    </div>
    <div class="score-pill">{score_label} {r['score']:.4f}</div>
  </div>
  <div class="score-track"><div class="score-fill" style="width:{pct:.1f}%"></div></div>
  <p class="snippet">{highlight(snippet, query_terms)}</p>
  {contrib_html}
</div>"""
        )
    st.markdown(extra_chips + "".join(cards), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Boot
# ---------------------------------------------------------------------------
ir_index = get_ir_index()
stats = ir_index.statistics()
sources = {rec["source"] for rec in ir_index.documents.values()}

st.markdown(
    f"""
<div class="hero">
  <div class="hero-tag">Information Retrieval · Graduation Project</div>
  <h1>NEXUS <span class="grad">IR &amp; RAG</span> Studio</h1>
  <p class="hero-en">A complete classical Information Retrieval engine — inverted index, Boolean &amp; positional queries,
  tolerant retrieval, TF-IDF and BM25 — unified with a hybrid Retrieval-Augmented Generation pipeline sharing one document collection.</p>
  <p class="hero-ar" dir="rtl">محرك بحث كلاسيكي متكامل في استرجاع المعلومات، مدعوم بخط توليد هجين (RAG) يجمع بين BM25 والبحث الدلالي عبر دمج الرُّتب (RRF)، ويعملان معًا على نفس مجموعة المستندات.</p>
  <div class="hero-badges">
    <span class="hero-badge"><b>Offline IR</b> · no LLM required</span>
    <span class="hero-badge"><b>BM25</b> + <b>TF-IDF lnc.ltc</b></span>
    <span class="hero-badge"><b>Permuterm</b> · <b>Soundex</b> · <b>Edit Distance</b></span>
    <span class="hero-badge"><b>Hybrid RAG</b> · BM25 + Semantic + RRF</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

render_kpi_grid(
    [
        (ICON_FILES, str(len(sources)), "Documents", "shared collection"),
        (ICON_PAGES, f"{stats['documents']:,}", "Indexed Pages", "page-level records"),
        (ICON_VOCAB, f"{stats['vocabulary']:,}", "Vocabulary", "stemmed terms"),
        (ICON_SURF, f"{stats['surface_vocabulary']:,}", "Surface Terms", "for tolerant search"),
        (ICON_POSTINGS, f"{stats['posting_entries']:,}", "Posting Entries", "(docID, tf) pairs"),
        (ICON_AVG, f"{stats['average_document_length']:.0f}", "Avg Doc Length", "tokens per page"),
    ]
)

tabs = st.tabs(["Search · IR", "RAG Q&A", "Documents", "Index Inspector", "Evaluation"])

# ---------------------------------------------------------------------------
# TAB 1: CLASSICAL IR SEARCH
# ---------------------------------------------------------------------------
MODES = [
    "TF-IDF Cosine (lnc.ltc)",
    "BM25 (Okapi)",
    "Boolean (AND / OR / NOT)",
    "Phrase (Positional Index)",
    "Wildcard (Permuterm Index)",
    "Soundex (Phonetic)",
]
EXAMPLES = {
    "inverted index postings": "TF-IDF Cosine (lnc.ltc)",
    "ranking algorithms": "BM25 (Okapi)",
    "information AND retrieval": "Boolean (AND / OR / NOT)",
    "inverted index": "Phrase (Positional Index)",
    "comp*": "Wildcard (Permuterm Index)",
    "Herman": "Soundex (Phonetic)",
}

with tabs[0]:
    st.markdown('<div class="sec-title">Classical Information Retrieval</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">100% offline retrieval — no LLM involved. Try a quick example or type your own query below.</div>',
        unsafe_allow_html=True,
    )

    picked = st.pills(
        "Quick examples",
        list(EXAMPLES.keys()),
        key="ir_example",
        label_visibility="collapsed",
    )
    if picked and picked != st.session_state.get("_last_example"):
        st.session_state["_last_example"] = picked
        st.session_state["ir_query"] = picked
        st.session_state["ir_mode"] = EXAMPLES[picked]

    col1, col2, col3 = st.columns([3.2, 1.9, 0.9], vertical_alignment="bottom")
    with col1:
        query = st.text_input(
            "Enter your query",
            key="ir_query",
            placeholder="e.g., inverted index · Brutus AND Caesar · comp* · inverted index",
        )
    with col2:
        mode = st.selectbox("Retrieval Mode", MODES, key="ir_mode")
    with col3:
        top_k = st.number_input("Top-K", min_value=1, max_value=50, value=config.DEFAULT_TOP_K, key="ir_topk")

    search_clicked = st.button("Search", type="primary", key="ir_search_btn")

    if search_clicked and query.strip():
        if stats["documents"] == 0:
            st.warning("No documents indexed yet. Upload files in the Documents tab.")
        else:
            q = query.strip()
            terms = re.findall(r"[A-Za-z0-9]+", q)
            result = {"mode": mode, "query": q, "terms": terms}
            if mode == MODES[0]:
                res = tfidf_cosine_lnc_ltc(q, ir_index, top_k=int(top_k))
                result.update(kind="ranked", results=res, score_label="cos")
                if not res:
                    result["suggestions"] = spelling_suggestions(q.split()[0], ir_index)
            elif mode == MODES[1]:
                res = bm25_search(q, ir_index, top_k=int(top_k))
                result.update(kind="ranked", results=res, score_label="bm25")
                if not res:
                    result["suggestions"] = spelling_suggestions(q.split()[0], ir_index)
            elif mode == MODES[2]:
                doc_ids = boolean_search(q, ir_index)
                result.update(kind="docs", doc_ids=doc_ids)
            elif mode == MODES[3]:
                doc_ids = phrase_search(q, ir_index)
                result.update(kind="docs", doc_ids=doc_ids)
            elif mode == MODES[4]:
                matched_terms, doc_ids = wildcard_search(q, ir_index)
                result.update(kind="docs", doc_ids=doc_ids, matched_terms=matched_terms)
            else:
                matched_terms, doc_ids = soundex_search(q, ir_index)
                result.update(kind="docs", doc_ids=doc_ids, matched_terms=matched_terms)
            st.session_state["ir_result"] = result

    result = st.session_state.get("ir_result")
    if result:
        st.markdown(
            f'<div class="hint-row">Mode: <code>{esc(result["mode"])}</code> · Query: <code>{esc(result["query"])}</code></div>',
            unsafe_allow_html=True,
        )
        if result["kind"] == "ranked":
            if result["results"]:
                label = f'<div class="hint-row">Showing top <b>{len(result["results"])}</b> ranked result(s).</div>'
                render_ranked_results(result["results"], result["score_label"], result["terms"], label)
            else:
                render_empty(
                    "<b>No matches found.</b><br>Check the spelling or try a different retrieval mode."
                )
                sugg = result.get("suggestions") or []
                if sugg:
                    chips = "".join(f'<span class="term-chip">{esc(s)}</span>' for s in sugg)
                    st.markdown(
                        f'<div style="margin-top:10px;color:#8d99ba;font-size:.85rem">Did you mean: {chips}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            doc_ids = result["doc_ids"]
            matched_terms = result.get("matched_terms", [])
            if matched_terms:
                chips = "".join(f'<span class="term-chip">{esc(t)}</span>' for t in matched_terms[:24])
                st.markdown(
                    f'<div class="hint-row" style="margin-bottom:10px">Matched vocabulary terms ({len(matched_terms)}):<br>{chips}</div>',
                    unsafe_allow_html=True,
                )
            shown = doc_ids[: int(top_k)]
            if shown:
                st.markdown(
                    f'<div class="hint-row">Matched <b>{len(doc_ids)}</b> document(s) — showing {len(shown)}.</div>',
                    unsafe_allow_html=True,
                )
                cards = []
                for rank, d in enumerate(shown, start=1):
                    rec = ir_index.documents[d]
                    cards.append(render_doc_card(rank, d, rec, result["terms"]))
                st.markdown("".join(cards), unsafe_allow_html=True)
            else:
                render_empty("<b>No documents matched.</b><br>Try adjusting the query or operator syntax.")

# ---------------------------------------------------------------------------
# TAB 2: HYBRID RAG Q&A
# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown('<div class="sec-title">Hybrid RAG Question Answering</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">Chunk-level BM25 + semantic embeddings (ChromaDB) fused with Reciprocal Rank Fusion, then answered with grounded citations.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.2, 1.2], vertical_alignment="bottom")
    with c1:
        chunk_size = st.number_input("Chunk Size (chars)", 200, 2000, config.CHUNK_SIZE, step=50, key="rag_chunk_size")
    with c2:
        overlap = st.number_input(
            "Chunk Overlap (chars)", 0, int(chunk_size) - 1, min(config.CHUNK_OVERLAP, int(chunk_size) - 1), step=20, key="rag_overlap"
        )
    with c3:
        rag_k = st.number_input("Retrieved Chunks (Top-K)", 1, 15, 5, key="rag_topk")
    with c4:
        rebuild_clicked = st.button("Build / Rebuild Index", key="rag_build_btn")

    if rebuild_clicked:
        records = load_directory(config.DOCUMENTS_DIR)
        if not records:
            st.warning("No documents found in data/documents.")
        else:
            with st.spinner("Chunking, encoding embeddings, and indexing into ChromaDB…"):
                n_chunks, _ = build_rag_indexes(records, int(chunk_size), int(overlap), force=True)
            st.session_state.pop("rag_answer", None)
            st.success(f"RAG index rebuilt with {n_chunks} chunks.")

    # Status line
    current_sig = rag_signature(int(chunk_size), int(overlap))
    rag_ready = st.session_state.get("rag_sig") == current_sig
    if rag_ready:
        st.markdown(
            f'<div class="hint-row">RAG index ready · <b>{st.session_state.get("rag_chunks_count", 0)}</b> chunks · model <code>{esc(config.EMBEDDING_MODEL)}</code> · RRF k={config.RRF_K}</div>',
            unsafe_allow_html=True,
        )

    question = st.text_input(
        "Ask a question about your documents",
        key="rag_question",
        placeholder="e.g., How does an inverted index support Boolean queries?",
    )
    ask_clicked = st.button("Ask RAG", type="primary", key="rag_ask_btn")

    if ask_clicked and question.strip():
        records = load_directory(config.DOCUMENTS_DIR)
        if not records:
            st.warning("No documents found in data/documents. Upload files in the Documents tab first.")
        else:
            if st.session_state.get("rag_sig") != current_sig:
                with st.spinner("Initializing hybrid RAG index (first run may download the embedding model)…"):
                    build_rag_indexes(records, int(chunk_size), int(overlap))
            if "chunk_kw_index" in st.session_state:
                vs = get_vector_store()
                with st.spinner("Retrieving chunks and generating answer…"):
                    retrieved = hybrid_retrieve(
                        question.strip(),
                        st.session_state["chunk_kw_index"],
                        vs,
                        top_k=int(rag_k),
                        rrf_k=config.RRF_K,
                    )
                    answer, citations = generate_rag_answer(question.strip(), retrieved)
                st.session_state["rag_answer"] = {
                    "question": question.strip(),
                    "answer": answer,
                    "citations": citations,
                    "rrf": [c.get("rrf_score") for c in retrieved],
                }

    rag_answer = st.session_state.get("rag_answer")
    if rag_answer:
        st.markdown(
            f'<div class="sec-title" style="margin-top:18px">Answer</div>'
            f'<div class="hint-row">Question: <code>{esc(rag_answer["question"])}</code></div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(rag_answer["answer"])
        citations = rag_answer["citations"]
        if citations:
            st.markdown('<div class="sec-title" style="margin-top:18px">Sources &amp; Citations</div>', unsafe_allow_html=True)
            blocks = []
            for c, score in zip(citations, rag_answer.get("rrf", [None] * len(citations))):
                score_html = ""
                if score is not None:
                    score_html = f' · <span style="color:#7dd3fc">RRF {score:.4f}</span>'
                blocks.append(
                    f"""<details class="citation" open>
  <summary><span class="cite-ref">[{c['ref']}]</span> {esc(c['source'])} — Page {c['page']}{score_html}</summary>
  <div class="cite-body">{esc(c['text'])}</div>
</details>"""
                )
            st.markdown("".join(blocks), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 3: DOCUMENTS
# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown('<div class="sec-title">Document Collection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">Upload PDF, TXT, DOCX, or HTML files. The classical IR index is rebuilt automatically after upload.</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload PDF, TXT, DOCX, or HTML files",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    if uploaded:
        upload_sig = "|".join(f"{f.name}:{f.size}" for f in uploaded)
        if st.session_state.get("_upload_sig") != upload_sig:
            saved = 0
            for f in uploaded:
                dest = config.DOCUMENTS_DIR / f.name
                dest.write_bytes(f.getvalue())
                saved += 1
            st.session_state["_upload_sig"] = upload_sig
            with st.spinner("Re-indexing the newly uploaded files…"):
                idx, recs = build_classical_ir()
            reset_after_corpus_change()
            st.success(f"Saved {saved} file(s) and re-indexed {len(recs)} page/document records.")

    col_a, col_b = st.columns([1, 3], vertical_alignment="bottom")
    with col_a:
        if st.button("Refresh / Re-index Classical IR", key="refresh_ir_btn"):
            with st.spinner("Building inverted index from scratch…"):
                idx, recs = build_classical_ir()
            reset_after_corpus_change()
            st.success(f"Indexed {len(recs)} page/document records.")
    with col_b:
        st.markdown(
            f'<div class="hint-row" style="margin:0 0 6px">Fingerprint: <code>{docs_fingerprint()[:12]}</code> · indexes auto-invalidate when files change.</div>',
            unsafe_allow_html=True,
        )

    files = sorted(p for p in config.DOCUMENTS_DIR.iterdir() if p.is_file())
    pages_per_source: dict[str, int] = {}
    for rec in ir_index.documents.values():
        pages_per_source[rec["source"]] = pages_per_source.get(rec["source"], 0) + 1

    st.markdown(f'<div class="sec-title" style="margin-top:20px">Current files ({len(files)})</div>', unsafe_allow_html=True)
    if files:
        cards = []
        for p in files:
            ext = p.suffix.lower().lstrip(".") or "file"
            pages = pages_per_source.get(p.name, 0)
            page_txt = f"{pages} pages indexed" if pages else "not indexed"
            cards.append(
                f"""<div class="file-card">
  <div class="file-ext ext-{esc(ext)}">{esc(ext.upper())}</div>
  <div>
    <div class="file-name">{esc(p.name)}</div>
    <div class="file-meta">{fmt_size(p.stat().st_size)} · {page_txt}</div>
  </div>
</div>"""
            )
        st.markdown(f'<div class="file-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    else:
        render_empty("<b>No files yet.</b><br>Upload documents above to start indexing.")

# ---------------------------------------------------------------------------
# TAB 4: INDEX INSPECTOR
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown('<div class="sec-title">Inverted Index Inspector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">Explore how the index stores stemmed terms: document frequency, postings lists (docID, tf), and skip pointers.</div>',
        unsafe_allow_html=True,
    )
    render_kpi_grid(
        [
            (ICON_PAGES, f"{stats['documents']:,}", "Documents", "indexed records"),
            (ICON_VOCAB, f"{stats['vocabulary']:,}", "Stemmed Vocabulary", "dictionary size"),
            (ICON_SURF, f"{stats['surface_vocabulary']:,}", "Surface Vocabulary", "tolerant index"),
            (ICON_POSTINGS, f"{stats['posting_entries']:,}", "Posting Entries", "total postings"),
            (ICON_AVG, f"{stats['average_document_length']:.0f}", "Avg Doc Length", "tokens / record"),
            (ICON_CHUNKS, f"{len(ir_index.permuterm):,}", "Permuterm Rotations", "wildcard index"),
        ]
    )
    lookup = st.text_input(
        "Inspect a stemmed term (e.g., retriev, index, invert, rank)",
        key="inspect_term",
        placeholder="Type a stemmed term and press Enter",
    )
    if lookup.strip():
        t = lookup.strip().lower()
        plist = ir_index.get_postings(t)
        df = ir_index.get_df(t)
        if not plist:
            try:
                sugg = spelling_suggestions(t, ir_index)
            except Exception:
                sugg = []
            render_empty(
                f"<b>No postings for “{esc(t)}”.</b><br>Terms are stored after Porter stemming (e.g., <code>retrieval → retriev</code>)."
            )
            if sugg:
                chips = "".join(f'<span class="term-chip">{esc(s)}</span>' for s in sugg)
                st.markdown(f'<div style="margin-top:10px">Did you mean: {chips}</div>', unsafe_allow_html=True)
        else:
            skip_count = len(ir_index.skip_pointers.get(t, {}))
            st.markdown(
                f'<div class="hint-row"><code>{esc(t)}</code> · df = <b>{df}</b> · postings = <b>{len(plist)}</b> · skip pointers = <b>{skip_count}</b></div>',
                unsafe_allow_html=True,
            )
            rows = []
            for pos, (d, tf) in enumerate(plist[:30], start=1):
                doc_id = ir_index.id_to_doc[d]
                rec = ir_index.documents.get(doc_id, {})
                rows.append(
                    f"""<tr>
  <td>{pos}</td>
  <td>{esc(doc_id)}</td>
  <td>{esc(rec.get('source', ''))} · p{rec.get('page', 1)}</td>
  <td><span class="tf-pill">{tf}</span></td>
</tr>"""
                )
            st.markdown(
                f"""<table class="post-table">
  <thead><tr><th>#</th><th>Document ID</th><th>Source · Page</th><th>tf</th></tr></thead>
  <tbody>{"".join(rows)}</tbody>
</table>""",
                unsafe_allow_html=True,
            )
            if len(plist) > 30:
                st.caption(f"Showing first 30 of {len(plist)} postings.")

# ---------------------------------------------------------------------------
# TAB 5: EVALUATION
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown('<div class="sec-title">IR Evaluation Benchmark</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">Precision@K, Recall@K, F1, MAP and MRR of TF-IDF (lnc.ltc) and BM25 on the labelled query set.</div>',
        unsafe_allow_html=True,
    )
    ec1, ec2 = st.columns([1, 3], vertical_alignment="bottom")
    with ec1:
        eval_k = st.number_input("Evaluation @K", min_value=1, max_value=20, value=5, key="eval_k")
        run_clicked = st.button("Run Benchmark", type="primary", key="eval_run_btn")
    if run_clicked:
        with st.spinner("Evaluating retrieval methods…"):
            report = run_benchmark(ir_index, config.EVAL_QUERIES_PATH, k=int(eval_k))
        st.session_state["eval_report"] = {"report": report, "k": int(eval_k)}

    eval_state = st.session_state.get("eval_report")
    if eval_state:
        report = eval_state["report"]
        if "error" in report:
            st.error(report["error"])
        else:
            k = eval_state["k"]
            titles = {
                "TF-IDF (lnc.ltc)": "Vector Space Model · lnc.ltc cosine",
                "BM25": "Okapi BM25 · k1=1.5, b=0.75",
            }
            cards = []
            for method, metrics in report["summary"].items():
                boxes = []
                for name, value in metrics.items():
                    pct = max(0.0, min(100.0, float(value) * 100.0))
                    boxes.append(
                        f"""<div class="metric-box">
  <div class="metric-name">{esc(name)}</div>
  <div class="metric-val">{float(value):.3f}</div>
  <div class="metric-bar"><div style="width:{pct:.1f}%"></div></div>
</div>"""
                    )
                cards.append(
                    f"""<div class="method-card">
  <div class="method-title">
    <div class="method-name">{esc(method)}</div>
    <div class="method-tag">{esc(titles.get(method, 'ranked retrieval'))}</div>
  </div>
  <div class="metric-grid">{"".join(boxes)}</div>
</div>"""
                )
            st.markdown("".join(cards), unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="margin-top:16px">Per-Query Results</div>', unsafe_allow_html=True)
            st.dataframe(report["per_query"], width="stretch", hide_index=True)
    else:
        render_empty(
            "<b>No benchmark run yet.</b><br>Click <b>Run Benchmark</b> to evaluate TF-IDF and BM25 against the labelled queries."
        )
