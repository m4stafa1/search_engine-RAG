from pathlib import Path
try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF releases
    import fitz
from docx import Document
from bs4 import BeautifulSoup

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".html", ".htm"}


def load_txt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{
        "doc_id": path.name,
        "source": path.name,
        "page": 1,
        "text": text,
    }]


def load_pdf(path: Path) -> list[dict]:
    records = []
    with fitz.open(path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                records.append({
                    "doc_id": f"{path.name}#p{page_num}",
                    "source": path.name,
                    "page": page_num,
                    "text": text,
                })
    return records


def load_docx(path: Path) -> list[dict]:
    doc = Document(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
    if not text:
        return []
    return [{
        "doc_id": path.name,
        "source": path.name,
        "page": 1,
        "text": text,
    }]


def load_html(path: Path) -> list[dict]:
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n").strip()
    if not text:
        return []
    return [{
        "doc_id": path.name,
        "source": path.name,
        "page": 1,
        "text": text,
    }]


def load_document(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".txt":
        return load_txt(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in {".html", ".htm"}:
        return load_html(path)
    return []


def load_directory(directory: Path) -> list[dict]:
    records = []
    if not directory.exists():
        return records
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                records.extend(load_document(path))
            except Exception as exc:
                print(f"[loaders] Skipping unreadable file {path.name}: {exc}")
    return records
