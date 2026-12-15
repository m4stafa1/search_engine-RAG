from src.preprocessing.text import preprocess
from src.query_processing.boolean import intersect_postings


def phrase_search(phrase: str, index) -> list[str]:
    """
    Exact phrase search using the Positional Index (Lecture 4):
    1. Intersect postings lists for all terms.
    2. Verify consecutive positions: pos(t_{i+1}) == pos(t_i) + 1.
    """
    terms = preprocess(phrase)
    if not terms:
        return []
    if len(terms) == 1:
        return [index.id_to_doc[d] for d, _ in index.get_postings(terms[0])]

    # Intersect docIDs first (ordered by ascending df)
    ordered = sorted(set(terms), key=lambda t: index.get_df(t))
    common_docs = [d for d, _ in index.get_postings(ordered[0])]
    for t in ordered[1:]:
        common_docs = intersect_postings(common_docs, [d for d, _ in index.get_postings(t)])
        if not common_docs:
            return []

    # Check consecutive positions in each candidate document
    matches = []
    for doc_int_id in common_docs:
        pos_lists = [index.positions[t][doc_int_id] for t in terms]
        # Start from positions of first term
        for start_pos in pos_lists[0]:
            if all((start_pos + offset) in pos_lists[offset] for offset in range(1, len(terms))):
                matches.append(index.id_to_doc[doc_int_id])
                break
    return matches
