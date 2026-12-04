import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.rag.retriever import distance_to_score  # noqa: E402


def test_distance_to_score():
    assert distance_to_score(0.0) == 1.0
    assert distance_to_score(0.25) == 0.75
    assert distance_to_score(1.4) == 0.0  # clamped
    assert distance_to_score(-0.1) == 1.0


def _fake(query, strategy, k, retrieval=None, rerank=None):
    r = {"rank": 1, "chunk_id": "A-x-0000", "score": 0.82, "distance": 0.18, "text": "hello",
         "doc_id": "x", "title": "X", "url": "https://x/#h", "section_heading": "H",
         "section_path": "H", "strategy": strategy}
    return {"results": [r], "timings": {"embed_ms": 1.0, "search_ms": 2.0}, "retrieval": retrieval or "vector", "rerank": bool(rerank), "top_score": 0.82}


def test_search_endpoint(monkeypatch):
    monkeypatch.setattr("app.api.search.run_search", _fake)
    c = TestClient(app)
    res = c.post("/search", json={"query": "q", "strategy": "B", "k": 3})
    assert res.status_code == 200 and res.json()["top_score"] == 0.82


def test_search_validation():
    c = TestClient(app)
    assert c.post("/search", json={"query": "", "k": 5}).status_code == 422
    assert c.post("/search", json={"query": "q", "k": 99}).status_code == 422
    assert c.post("/search", json={"query": "q", "strategy": "Z"}).status_code == 422
