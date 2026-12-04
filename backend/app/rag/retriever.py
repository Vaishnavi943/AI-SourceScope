"""Search over a strategy's chunks. Three optional stages, each switchable per request:

  1. vector search (always)           cosine similarity from Chroma
  2. hybrid (retrieval="hybrid")      + BM25 keyword ranking, merged with Reciprocal Rank Fusion
  3. rerank (rerank=True)             a cross-encoder re-scores the top candidates against the question

SCORE CONVERSION: collections use cosine *distance*: distance = 1 - cosine_similarity.
Our vectors are normalised, so  score = clamp(1 - distance, 0, 1).  Higher = more similar.
Scores are NOT probabilities.

IMPORTANT DESIGN CHOICE: `score` is ALWAYS the vector cosine similarity (BM25-only candidates get their
cosine computed from the stored embedding), and `top_score` is always the best vector similarity.
So the abstention cut-off means the same thing in every mode, and changing the ranking
(hybrid / rerank) never silently changes when the system abstains.
"""
import json
import time
from functools import lru_cache

from app.config import settings
from app.rag.fusion import fuse, tokenize

TRACE_FIELDS = ("vector_rank", "bm25_rank", "rrf_score", "rerank_score")


def distance_to_score(distance: float) -> float:
    return max(0.0, min(1.0, 1.0 - float(distance)))


def _ms(t0: float, t1: float) -> float:
    return round((t1 - t0) * 1000, 1)


@lru_cache(maxsize=2)
def _bm25(strategy: str):
    """BM25 index over the chunks saved by build_index.py. Title + section are indexed with the text."""
    from rank_bm25 import BM25Okapi
    path = settings.chunks_dir / f"chunks_{strategy}.jsonl"
    if not path.exists():
        raise RuntimeError(f"{path.name} missing. Run: python scripts/build_index.py --strategy {strategy}")
    chunks = [json.loads(line) for line in open(path, encoding="utf-8")]
    corpus = [tokenize(f"{c['title']} {c['section_path']} {c['text']}") for c in chunks]
    return BM25Okapi(corpus), chunks


def _bm25_top(query: str, strategy: str, n: int) -> list[dict]:
    index, chunks = _bm25(strategy)
    q = tokenize(query)
    if not q:
        return []
    scores = index.get_scores(q)
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:n]
    return [chunks[i] for i in order if scores[i] > 0]


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(settings.reranker_model)


def _candidate(meta: dict, text: str, cosine: float) -> dict:
    score = max(0.0, min(1.0, float(cosine)))
    return {"chunk_id": meta["chunk_id"], "score": round(score, 4), "distance": round(1.0 - score, 4), "text": text,
            "doc_id": meta["doc_id"], "title": meta["title"], "url": meta["url"],
            "section_heading": meta.get("section_heading", ""), "section_path": meta.get("section_path", ""),
            "strategy": meta["strategy"]}


def _cosines(collection, ids: list[str], qvec: list[float]) -> dict[str, float]:
    """Cosine similarity of the question to chunks that vector search did not return (BM25-only hits)."""
    if not ids:
        return {}
    import numpy as np
    got = collection.get(ids=ids, include=["embeddings"])
    q = np.asarray(qvec, dtype=float)
    return {cid: float(np.dot(np.asarray(emb, dtype=float), q)) for cid, emb in zip(got["ids"], got["embeddings"])}


def search(query: str, strategy: str = "A", k: int | None = None,
           retrieval: str | None = None, rerank: bool | None = None) -> dict:
    from app.rag.embeddings import get_embedder
    from app.rag.vectorstore import get_collection

    k = k or settings.top_k
    retrieval = retrieval or settings.retrieval_mode
    rerank = settings.rerank if rerank is None else rerank
    if retrieval not in ("vector", "hybrid"):
        raise ValueError(f"retrieval must be 'vector' or 'hybrid', got {retrieval!r}")
    pool = max(k, settings.candidate_pool) if (retrieval == "hybrid" or rerank) else k

    t0 = time.perf_counter()
    qvec = get_embedder().embed_query(query)
    t1 = time.perf_counter()
    col = get_collection(strategy)
    res = col.query(query_embeddings=[qvec], n_results=pool, include=["documents", "metadatas", "distances"])
    t2 = time.perf_counter()
    vec = []
    for i, (text, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1):
        c = _candidate(meta, text, 1.0 - float(dist))
        c["vector_rank"] = i
        vec.append(c)
    timings = {"embed_ms": _ms(t0, t1), "search_ms": _ms(t1, t2)}
    ordered = vec

    if retrieval == "hybrid":
        tb = time.perf_counter()
        bm = _bm25_top(query, strategy, settings.candidate_pool)
        have = {c["chunk_id"]: c for c in vec}
        cos = _cosines(col, [c["chunk_id"] for c in bm if c["chunk_id"] not in have], qvec)
        bm_cands = []
        for ch in bm:
            if ch["chunk_id"] in have:
                bm_cands.append(have[ch["chunk_id"]])
            elif ch["chunk_id"] in cos:  # skip chunks missing from the index (stale jsonl)
                bm_cands.append(_candidate(ch, ch["text"], cos[ch["chunk_id"]]))
        ordered = fuse(vec[:settings.candidate_pool], bm_cands, settings.rrf_k)
        timings["bm25_ms"] = _ms(tb, time.perf_counter())

    if rerank and ordered:
        tr = time.perf_counter()
        pool_list = [dict(c) for c in ordered[:settings.candidate_pool]]
        scores = get_reranker().predict([(query, c["text"]) for c in pool_list])
        for c, s in zip(pool_list, scores):
            c["rerank_score"] = round(float(s), 4)
        ordered = sorted(pool_list, key=lambda c: -c["rerank_score"])
        timings["rerank_ms"] = _ms(tr, time.perf_counter())

    results = []
    for rank, c in enumerate(ordered[:k], start=1):
        item = {key: c[key] for key in ("chunk_id", "score", "distance", "text", "doc_id", "title", "url",
                                        "section_heading", "section_path", "strategy")}
        item["rank"] = rank
        item.update({f: c[f] for f in TRACE_FIELDS if c.get(f) is not None})
        results.append(item)
    timings["total_ms"] = _ms(t0, time.perf_counter())
    return {"results": results, "timings": timings, "retrieval": retrieval, "rerank": bool(rerank),
            "top_score": vec[0]["score"] if vec else 0.0}
