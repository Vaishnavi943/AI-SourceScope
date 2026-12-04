"""Pure helpers for hybrid search (no ML imports, unit-tested).

Reciprocal Rank Fusion (RRF): each ranker contributes 1 / (k + rank) for a chunk, and the
contributions add up. It needs only ranks, so BM25 scores and cosine similarities (different
scales) can be combined without any normalisation. k=60 is the value from the original paper.
"""
import re

STOPWORDS = frozenset(
    "a an the is are was be to of in on for and or do does did how i my me with it its can what when which that this "
    "use using you your from as at by".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens minus stopwords. 'max_length' -> ['max', 'length'] on both sides."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos)
    return scores


def fuse(vector: list[dict], bm25: list[dict], rrf_k: int = 60) -> list[dict]:
    """Merge two best-first candidate lists (items need chunk_id; items must already carry a cosine `score`).
    Returns copies annotated with vector_rank / bm25_rank / rrf_score, best RRF first
    (ties: better vector rank, then better BM25 rank)."""
    v_rank = {c["chunk_id"]: i for i, c in enumerate(vector, start=1)}
    b_rank = {c["chunk_id"]: i for i, c in enumerate(bm25, start=1)}
    rrf = rrf_fuse([[c["chunk_id"] for c in vector], [c["chunk_id"] for c in bm25]], rrf_k)
    by_id = {c["chunk_id"]: c for c in bm25}
    by_id.update({c["chunk_id"]: c for c in vector})  # vector copy wins (same data either way)
    merged = []
    for cid, c in by_id.items():
        item = dict(c)
        item.update(vector_rank=v_rank.get(cid), bm25_rank=b_rank.get(cid), rrf_score=round(rrf[cid], 6))
        merged.append(item)
    merged.sort(key=lambda c: (-c["rrf_score"], c["vector_rank"] or 10**6, c["bm25_rank"] or 10**6))
    return merged
