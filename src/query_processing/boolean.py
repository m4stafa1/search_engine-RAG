import re
from src.preprocessing.text import preprocess


def intersect_postings(
    p1: list[int],
    p2: list[int],
    skips1: dict[int, tuple[int, int]] | None = None,
    skips2: dict[int, tuple[int, int]] | None = None,
) -> list[int]:
    """
    Linear-time sorted postings intersection (Lecture 2) with optional
    sqrt(L) skip pointers (Lecture 4).
    """
    answer = []
    i, j = 0, 0
    while i < len(p1) and j < len(p2):
        d1, d2 = p1[i], p2[j]
        if d1 == d2:
            answer.append(d1)
            i += 1
            j += 1
        elif d1 < d2:
            if skips1 and i in skips1 and skips1[i][1] <= d2:
                while i in skips1 and skips1[i][1] <= d2:
                    i = skips1[i][0]
            else:
                i += 1
        else:
            if skips2 and j in skips2 and skips2[j][1] <= d1:
                while j in skips2 and skips2[j][1] <= d1:
                    j = skips2[j][0]
            else:
                j += 1
    return answer


def union_postings(p1: list[int], p2: list[int]) -> list[int]:
    """Sorted postings union in O(x + y)."""
    answer = []
    i, j = 0, 0
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            answer.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            answer.append(p1[i])
            i += 1
        else:
            answer.append(p2[j])
            j += 1
    answer.extend(p1[i:])
    answer.extend(p2[j:])
    return answer


def complement_postings(p: list[int], total_docs: int) -> list[int]:
    """Complement against universe [0, total_docs - 1]."""
    p_set = set(p)
    return [d for d in range(total_docs) if d not in p_set]


def _tokenize_boolean(query: str) -> list[str]:
    return re.findall(r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+", query)


def _to_rpn(tokens: list[str]) -> list[str]:
    prec = {"NOT": 3, "AND": 2, "OR": 1}
    output = []
    ops = []
    for tok in tokens:
        upper = tok.upper()
        if upper in prec:
            while ops and ops[-1] != "(" and prec.get(ops[-1], 0) >= prec[upper]:
                output.append(ops.pop())
            ops.append(upper)
        elif tok == "(":
            ops.append("(")
        elif tok == ")":
            while ops and ops[-1] != "(":
                output.append(ops.pop())
            if ops and ops[-1] == "(":
                ops.pop()
        else:
            output.append(tok)
    while ops:
        output.append(ops.pop())
    return output


def boolean_search(query: str, index) -> list[str]:
    """
    Evaluate Boolean query (AND, OR, NOT, parentheses) using sorted postings
    merges. Pure conjunctions (t1 AND t2 AND ...) are ordered by ascending df
    as taught in Lecture 2.
    """
    tokens = _tokenize_boolean(query.strip())
    if not tokens:
        return []

    # Fast path: pure AND query -> sort terms by ascending df (Lecture 2 optimization)
    upper_tokens = [t.upper() for t in tokens]
    if "OR" not in upper_tokens and "NOT" not in upper_tokens and "(" not in upper_tokens:
        raw_terms = [t for t in tokens if t.upper() != "AND"]
        terms = []
        for rt in raw_terms:
            terms.extend(preprocess(rt))
        if not terms:
            return []
        terms.sort(key=lambda t: index.get_df(t))
        res = [d for d, _ in index.get_postings(terms[0])]
        skips = index.skip_pointers.get(terms[0])
        for t in terms[1:]:
            p = [d for d, _ in index.get_postings(t)]
            res = intersect_postings(res, p, skips, index.skip_pointers.get(t))
            skips = None
        return [index.id_to_doc[d] for d in res]

    # General RPN evaluation
    rpn = _to_rpn(tokens)
    if any(t == "(" or t == ")" for t in rpn):
        return []  # unbalanced parentheses
    stack: list[list[int]] = []
    total_docs = len(index.id_to_doc)

    for tok in rpn:
        if tok in {"AND", "OR"}:
            if len(stack) < 2:
                return []
            b, a = stack.pop(), stack.pop()
            stack.append(
                intersect_postings(a, b) if tok == "AND" else union_postings(a, b)
            )
        elif tok == "NOT":
            if not stack:
                return []
            stack.append(complement_postings(stack.pop(), total_docs))
        else:
            proc = preprocess(tok)
            if not proc:
                stack.append([])
            else:
                postings = [[d for d, _ in index.get_postings(t)] for t in proc]
                result = postings[0]
                for p in postings[1:]:
                    result = intersect_postings(result, p)
                stack.append(result)

    if len(stack) != 1:
        return []
    result_ids = stack[0]
    return [index.id_to_doc[d] for d in result_ids]
