import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlmodel")
from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402


def parse_sse(text: str):
    out = []
    for frame in text.strip().split("\n\n"):
        ev, data = frame.split("\n", 1)
        out.append((ev.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "sqlite_url", f"sqlite:///{tmp_path / 't.db'}")
    from app.db import session
    session.get_engine.cache_clear()
    session.init_db()
    from app.main import app
    return TestClient(app)


FINAL = {"answer": "Hi [1]", "citations": [{"n": 1, "chunk_id": "c", "title": "T", "url": "u"}], "invalid_citations": [],
         "passages": [], "abstained": False, "abstain_reason": None, "top_score": 0.9, "threshold": 0.35,
         "timings": {"total_ms": 1.0}, "usage": {"input_tokens": 1, "output_tokens": 1}, "model": "m",
         "prompt": {"system": "s", "user": "u"}, "strategy": "A", "k": 5}


def test_ask_streams_logs_and_feedback(client, monkeypatch):
    def fake(question, strategy, k, **kw):
        yield {"event": "retrieval", "data": {"passages": [], "top_score": 0.9}}
        yield {"event": "token", "data": {"text": "Hi"}}
        yield {"event": "final", "data": dict(FINAL)}
    monkeypatch.setattr("app.api.ask.ask_stream", fake)
    r = client.post("/ask", json={"question": "hello?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["retrieval", "token", "final"]
    qid = events[-1][1]["query_id"]
    assert client.post("/feedback", json={"query_id": qid, "rating": "down", "tag": "wrong_passage"}).status_code == 200
    assert client.post("/feedback", json={"query_id": 9999, "rating": "up"}).status_code == 404
    assert client.post("/feedback", json={"query_id": qid, "rating": "meh"}).status_code == 422


def test_ask_error_event(client, monkeypatch):
    def broken(question, strategy, k, **kw):
        raise RuntimeError("index missing")
        yield
    monkeypatch.setattr("app.api.ask.ask_stream", broken)
    events = parse_sse(client.post("/ask", json={"question": "q"}).text)
    assert events[0][0] == "error" and "index missing" in events[0][1]["message"]


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    from app.api import limits

    def fake(question, strategy, k, **kw):
        yield {"event": "final", "data": dict(FINAL)}
    monkeypatch.setattr("app.api.ask.ask_stream", fake)
    monkeypatch.setattr(settings, "rate_limit_per_hour", 1)
    limits.reset_limiters()
    try:
        assert client.post("/ask", json={"question": "first?"}).status_code == 200
        blocked = client.post("/ask", json={"question": "second?"})
        assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) >= 1 and "limit" in blocked.json()["detail"]
    finally:
        limits.reset_limiters()
