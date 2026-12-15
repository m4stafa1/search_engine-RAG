import re
import unicodedata
from nltk.stem import PorterStemmer

# Standard English stop words (Lecture 3)
DEFAULT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "his", "if", "in", "into", "is", "it", "its", "may", "might",
    "no", "not", "of", "off", "on", "or", "our", "out", "over", "shall", "she",
    "should", "that", "the", "their", "them", "these", "they", "this", "those",
    "to", "under", "up", "was", "we", "were", "while", "will", "with", "would",
    "you", "your"
})

_PORTER = PorterStemmer()


def normalize_text(text: str) -> str:
    """Case-fold to lowercase and strip accents/diacritics (Lecture 3)."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Extract alphanumeric tokens, preserving internal apostrophes."""
    normalized = normalize_text(text)
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", normalized)


def stem_token(token: str) -> str:
    """Apply Porter's 5-phase stemming algorithm (Lecture 3)."""
    return _PORTER.stem(token)


def preprocess(
    text: str,
    remove_stopwords: bool = True,
    stemming: bool = True,
) -> list[str]:
    """Full Lecture 3 preprocessing pipeline used identically for docs and queries."""
    tokens = tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in DEFAULT_STOPWORDS]
    if stemming:
        tokens = [stem_token(t) for t in tokens]
    return tokens
