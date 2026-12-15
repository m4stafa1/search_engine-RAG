import math
import pickle
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

from src.preprocessing.text import preprocess, tokenize


def soundex(word: str) -> str:
    """Compute 4-character Soundex code (Lecture 5)."""
    word = "".join(ch for ch in word.upper() if ch.isalpha())
    if not word:
        return ""
    first = word[0]
    mapping = {
        "B": "1", "F": "1", "P": "1", "V": "1",
        "C": "2", "G": "2", "J": "2", "K": "2", "Q": "2", "S": "2", "X": "2", "Z": "2",
        "D": "3", "T": "3",
        "L": "4",
        "M": "5", "N": "5",
        "R": "6",
    }
    encoded = [mapping.get(ch, "0") for ch in word[1:]]
    # Remove consecutive duplicate digits
    deduped = []
    prev = mapping.get(first, "0")
    for code in encoded:
        if code != prev:
            deduped.append(code)
            prev = code
    # Remove zeros and pad/truncate to 4 chars
    digits = [c for c in deduped if c != "0"]
    return (first + "".join(digits) + "000")[:4]


class InvertedIndex:
    """
    Classical Inverted Index (Lectures 2, 4, 5, 6):
    - Dictionary: term -> document frequency (df)
    - Postings: term -> sorted list of (int_doc_id, tf)
    - Skip pointers: term -> {index: (target_index, target_doc_id)} with sqrt(L) spacing
    - Positional index: term -> {int_doc_id: [pos1, pos2, ...]}
    - Tolerant structures: sorted surface vocabulary, permuterm rotations, 3-gram index, Soundex map
    """

    def __init__(self):
        self.documents: dict[str, dict] = {}
        self.id_to_doc: list[str] = []
        self.doc_to_id: dict[str, int] = {}
        self.doc_lengths: dict[int, int] = {}

        self.dictionary: dict[str, int] = {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.skip_pointers: dict[str, dict[int, tuple[int, int]]] = {}
        self.positions: dict[str, dict[int, list[int]]] = defaultdict(dict)

        # Tolerant retrieval structures (built on unstemmed surface tokens)
        self.surface_vocab: list[str] = []
        self.permuterm: list[tuple[str, str]] = []  # sorted (rotation, surface_term)
        self.kgrams: dict[str, set[str]] = defaultdict(set)
        self.soundex_map: dict[str, set[str]] = defaultdict(set)

        # Precomputed L2 document norms for lnc.ltc cosine similarity
        self.doc_norms: dict[int, float] = {}

    def build(self, records: list[dict]) -> None:
        """Build the index from scratch using (term, docID) sorting and merging."""
        self.__init__()
        term_doc_pairs: list[tuple[str, int, int]] = []  # (term, int_id, pos)
        surface_set: set[str] = set()

        for rec in records:
            doc_id = rec["doc_id"]
            if doc_id in self.doc_to_id:
                continue
            int_id = len(self.id_to_doc)
            self.id_to_doc.append(doc_id)
            self.doc_to_id[doc_id] = int_id
            self.documents[doc_id] = rec

            # Surface tokens for tolerant retrieval
            for tok in tokenize(rec["text"]):
                surface_set.add(tok)

            # Preprocessed tokens for inverted & positional index
            processed = preprocess(rec["text"])
            self.doc_lengths[int_id] = len(processed)

            # Compute lnc (log tf) document norm
            tf_counts = Counter(processed)
            norm_sq = sum((1.0 + math.log10(tf)) ** 2 for tf in tf_counts.values())
            self.doc_norms[int_id] = math.sqrt(norm_sq) if norm_sq > 0 else 1.0

            for pos, term in enumerate(processed):
                term_doc_pairs.append((term, int_id, pos))

        # Lecture 2 core step: sort by (term, docID, pos)
        term_doc_pairs.sort(key=lambda x: (x[0], x[1], x[2]))

        # Merge into Dictionary, sorted Postings, and Positional Index
        cur_term = None
        cur_doc = None
        cur_positions: list[int] = []

        def _flush_doc(term: str, doc: int, pos_list: list[int]):
            self.postings[term].append((doc, len(pos_list)))
            self.positions[term][doc] = pos_list

        for term, int_id, pos in term_doc_pairs:
            if term != cur_term:
                if cur_term is not None and cur_doc is not None:
                    _flush_doc(cur_term, cur_doc, cur_positions)
                cur_term = term
                cur_doc = int_id
                cur_positions = [pos]
            elif int_id != cur_doc:
                if cur_doc is not None:
                    _flush_doc(cur_term, cur_doc, cur_positions)
                cur_doc = int_id
                cur_positions = [pos]
            else:
                cur_positions.append(pos)

        if cur_term is not None and cur_doc is not None:
            _flush_doc(cur_term, cur_doc, cur_positions)

        # Populate df and sqrt(L) skip pointers (Lecture 4)
        for term, plist in self.postings.items():
            self.dictionary[term] = len(plist)
            L = len(plist)
            step = int(math.sqrt(L))
            if step > 1:
                skips = {}
                for i in range(0, L - step, step):
                    target = i + step
                    skips[i] = (target, plist[target][0])
                self.skip_pointers[term] = skips

        # Build Tolerant Retrieval structures (Lecture 5)
        self.surface_vocab = sorted(surface_set)
        rotations = []
        for word in self.surface_vocab:
            padded = f"{word}$"
            for i in range(len(padded)):
                rotations.append((padded[i:] + padded[:i], word))
            k_padded = f"${word}$"
            for i in range(max(1, len(k_padded) - 2)):
                self.kgrams[k_padded[i:i + 3]].add(word)
            code = soundex(word)
            if code:
                self.soundex_map[code].add(word)
        rotations.sort(key=lambda x: x[0])
        self.permuterm = rotations

    def get_postings(self, term: str) -> list[tuple[int, int]]:
        return self.postings.get(term, [])

    def get_df(self, term: str) -> int:
        return self.dictionary.get(term, 0)

    def permuterm_prefix_search(self, prefix: str) -> list[str]:
        """Binary search on sorted permuterm rotations for prefix*."""
        if not self.permuterm:
            return []
        idx = bisect_left(self.permuterm, (prefix, ""))
        matches = set()
        while idx < len(self.permuterm) and self.permuterm[idx][0].startswith(prefix):
            matches.add(self.permuterm[idx][1])
            idx += 1
        return sorted(matches)

    def statistics(self) -> dict:
        n_docs = len(self.documents)
        return {
            "documents": n_docs,
            "vocabulary": len(self.dictionary),
            "surface_vocabulary": len(self.surface_vocab),
            "posting_entries": sum(len(v) for v in self.postings.values()),
            "average_document_length": (
                sum(self.doc_lengths.values()) / n_docs if n_docs else 0.0
            ),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "InvertedIndex":
        with open(path, "rb") as f:
            return pickle.load(f)
