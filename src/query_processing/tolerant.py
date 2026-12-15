from src.preprocessing.text import normalize_text, stem_token
from src.indexing.inverted_index import soundex


def edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance via dynamic programming (Lecture 5)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _kgrams(word: str, k: int = 3) -> set[str]:
    padded = f"${word}$"
    if len(padded) < k:
        return {padded}
    return {padded[i:i + k] for i in range(len(padded) - k + 1)}


def jaccard_coefficient(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def spelling_suggestions(term: str, index, limit: int = 5, jaccard_threshold: float = 0.2) -> list[str]:
    """
    Isolated-word spelling correction (Lecture 5):
    1. Filter surface vocabulary using 3-gram Jaccard overlap.
    2. Rank candidates by Levenshtein edit distance.
    """
    q = normalize_text(term).strip()
    if not q or not index.surface_vocab:
        return []
    q_grams = _kgrams(q, k=3)
    candidates = []
    for word in index.surface_vocab:
        w_grams = _kgrams(word, k=3)
        if jaccard_coefficient(q_grams, w_grams) >= jaccard_threshold:
            dist = edit_distance(q, word)
            if dist <= max(2, len(q) // 3):
                candidates.append((dist, word))
    candidates.sort(key=lambda x: (x[0], x[1]))
    return [w for _, w in candidates[:limit]]


def wildcard_search(pattern: str, index) -> tuple[list[str], list[str]]:
    """
    Permuterm Index wildcard search (Lecture 5):
    Rotates pattern so '*' is at the end, then binary-searches sorted rotations.
    Returns (matched_surface_terms, matched_doc_ids).
    """
    pat = normalize_text(pattern).strip()
    if not pat:
        return [], []
    if "*" not in pat:
        stemmed = stem_token(pat)
        docs = [index.id_to_doc[d] for d, _ in index.get_postings(stemmed)]
        return ([pat] if pat in index.surface_vocab else []), docs

    parts = pat.split("*")
    if len(parts) == 2:
        # X* -> $X*, *X -> X$*, X*Y -> Y$X*
        rot_prefix = f"{parts[1]}${parts[0]}"
        matched_terms = index.permuterm_prefix_search(rot_prefix)
    else:
        # Multi-wildcard: filter using first/last rotation then verify middle parts
        rot_prefix = f"{parts[-1]}${parts[0]}"
        candidates = index.permuterm_prefix_search(rot_prefix)
        matched_terms = []
        for w in candidates:
            pos = 0
            ok = True
            for part in parts:
                if not part:
                    continue
                found = w.find(part, pos)
                if found == -1:
                    ok = False
                    break
                pos = found + len(part)
            if ok:
                matched_terms.append(w)

    doc_ids = set()
    for term in matched_terms:
        stemmed = stem_token(term)
        for d, _ in index.get_postings(stemmed):
            doc_ids.add(index.id_to_doc[d])
    return matched_terms, sorted(doc_ids)


def soundex_search(term: str, index) -> tuple[list[str], list[str]]:
    """Optional phonetic search using Soundex (Lecture 5)."""
    code = soundex(term)
    if not code:
        return [], []
    matched_terms = sorted(index.soundex_map.get(code, set()))
    doc_ids = set()
    for w in matched_terms:
        for d, _ in index.get_postings(stem_token(w)):
            doc_ids.add(index.id_to_doc[d])
    return matched_terms, sorted(doc_ids)
