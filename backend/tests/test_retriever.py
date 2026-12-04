"""Retriever behaviour against fakes: no Chroma, no embedding model, no network."""
import sys
import types

import pytest

from app.config import settings
from app.rag import retriever


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class FakeEmbedder:
    def embed_query(self, q):
        return [1.0, 0.0]


class FakeCollection:
    """rows: id -> (text, doc_id, section, vector). Unit vectors, so cosine == dot."""
    def __init__(self, rows):
        self.rows = rows

    def _meta(self, cid):
        text, doc, sec, _ = self.rows[cid]
        return {"chunk_id": cid, "doc_id": doc, "title": doc, "url": f"https://x/{doc}", "section_heading": sec, "section_path": sec, "strategy": "A"}

    def query(self, query_embeddings, n_results, include):
        q = query_embeddings[0]
        order = sorted(self.rows, key=lambda c: -dot(q, self.rows[c][3]))[:n_results]
        return {"documents": [[self.rows[c][0] for c in order]], "metadatas": [[self._meta(c) for c in order]],
                "distances": [[1.0 - dot(q, self.rows[c][3]) for c in order]]}

    def get(self, ids, include):
        ids = [i for i in ids if i in self.rows]
        return {"ids": ids, "embeddings": [self.rows[i][3] for i in ids]}


ROWS = {"c1": ("alpha", "d1", "S1", [1.0, 0.0]),        # cosine 1.0
        "c2": ("beta", "d2", "S2", [0.8, 0.6]),         # 0.8
        "c3": ("gamma", "d3", "S3", [0.6, 0.8]),        # 0.6
        "c4": ("delta", "d4", "S4", [0.0, 1.0])}        # 0.0


def install(monkeypatch, rows=ROWS, pool=2):
    emb = types.ModuleType("app.rag.embeddings"); emb.get_embedder = lambda: FakeEmbedder()
    vs = types.ModuleType("app.rag.vectorstore"); vs.get_collection = lambda strategy: FakeCollection(rows)
    monkeypatch.setitem(sys.modules, "app.rag.embeddings", emb)
    monkeypatch.setitem(sys.modules, "app.rag.vectorstore", vs)
    monkeypatch.setattr(settings, "candidate_pool", pool)
    monkeypatch.setattr(settings, "rrf_k", 60)


def test_vector_search_orders_scores_and_reports_top_score(monkeypatch):
    install(monkeypatch)
    out = retriever.search("q", "A", 2, retrieval="vector", rerank=False)
    assert [r["chunk_id"] for r in out["results"]] == ["c1", "c2"] and [r["rank"] for r in out["results"]] == [1, 2]
    assert [r["score"] for r in out["results"]] == [1.0, 0.8] and out["top_score"] == 1.0
    assert out["retrieval"] == "vector" and out["rerank"] is False
    assert out["results"][0]["vector_rank"] == 1 and "bm25_rank" not in out["results"][0] and "rerank_score" not in out["results"][0]
    assert {"embed_ms", "search_ms", "total_ms"} <= set(out["timings"]) and "bm25_ms" not in out["timings"]


def test_hybrid_surfaces_a_keyword_only_hit_and_scores_it_by_cosine(monkeypatch):
    install(monkeypatch, pool=2)                      # vector search only looks at the top 2: c3 is invisible to it
    c3 = dict(retriever_chunk("c3", "gamma", "d3", "S3"))
    monkeypatch.setattr(retriever, "_bm25_top", lambda query, strategy, n: [c3, retriever_chunk("c1", "alpha", "d1", "S1")])
    out = retriever.search("q", "A", 3, retrieval="hybrid", rerank=False)
    by = {r["chunk_id"]: r for r in out["results"]}
    assert set(by) == {"c1", "c2", "c3"}
    assert by["c3"]["bm25_rank"] == 1 and "vector_rank" not in by["c3"] and by["c3"]["score"] == 0.6     # cosine from its stored embedding
    assert by["c1"]["vector_rank"] == 1 and by["c1"]["bm25_rank"] == 2
    assert out["results"][0]["chunk_id"] == "c1"       # found by both rankers: wins the fusion
    assert out["top_score"] == 1.0 and "bm25_ms" in out["timings"]


def retriever_chunk(cid, text, doc, sec):
    return {"chunk_id": cid, "text": text, "doc_id": doc, "title": doc, "url": f"https://x/{doc}", "section_heading": sec, "section_path": sec, "strategy": "A"}


def test_rerank_changes_order_but_not_scores_or_top_score(monkeypatch):
    install(monkeypatch, pool=4)

    class Reverser:
        def predict(self, pairs):                      # prefers the passage the vector search liked LEAST
            return [-len(text) if text == "alpha" else 10.0 - i for i, (_, text) in enumerate(pairs)]
    monkeypatch.setattr(retriever, "get_reranker", lambda: Reverser())
    out = retriever.search("q", "A", 2, retrieval="vector", rerank=True)
    ids = [r["chunk_id"] for r in out["results"]]
    assert ids[0] != "c1" and out["results"][0]["rerank_score"] >= out["results"][1]["rerank_score"]
    cos = {k: v[3][0] for k, v in ROWS.items()}
    assert all(r["score"] == cos[r["chunk_id"]] for r in out["results"])     # `score` stays the vector cosine
    assert out["top_score"] == 1.0                      # abstention keeps using the best VECTOR similarity
    assert "rerank_ms" in out["timings"] and out["rerank"] is True


def test_invalid_mode_and_defaults(monkeypatch):
    install(monkeypatch)
    with pytest.raises(ValueError):
        retriever.search("q", "A", 2, retrieval="semantic")
    monkeypatch.setattr(settings, "retrieval_mode", "vector")
    monkeypatch.setattr(settings, "rerank", False)
    assert retriever.search("q", "A", 1)["retrieval"] == "vector"


def test_distance_to_score_edges():
    assert retriever.distance_to_score(0.0) == 1.0 and retriever.distance_to_score(1.0) == 0.0
    assert retriever.distance_to_score(1.7) == 0.0 and retriever.distance_to_score(-0.2) == 1.0   # clamped to [0, 1]


def test_real_bm25_index_ranks_keyword_matches(tmp_path, monkeypatch):
    pytest.importorskip("rank_bm25")
    import json
    chunks = [retriever_chunk("c1", "Use Query with max_length to limit a string parameter", "q", "Validation"),
              retriever_chunk("c2", "Middleware runs for every request before it reaches a path operation", "m", "Middleware"),
              retriever_chunk("c3", "WebSockets let a client and server exchange messages", "w", "WebSockets")]
    with open(tmp_path / "chunks_A.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    monkeypatch.setattr(settings, "chunks_dir", tmp_path)
    retriever._bm25.cache_clear()
    try:
        top = retriever._bm25_top("how do I use max length validation", "A", 3)
        assert top and top[0]["chunk_id"] == "c1"
        assert retriever._bm25_top("how do I", "A", 3) == []      # only stopwords: nothing to match
        assert all(c["chunk_id"] != "c3" for c in retriever._bm25_top("middleware request", "A", 3))
    finally:
        retriever._bm25.cache_clear()
