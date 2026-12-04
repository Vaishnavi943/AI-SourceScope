"""HTTP-level tests of agentic /ask, /ask/resume, /threads and /runs (needs fastapi, langgraph, sqlmodel)."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")
pytest.importorskip("sqlmodel")
from fastapi.testclient import TestClient  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from app.config import settings  # noqa: E402
from tests.graph_fakes import all_relevant, grounded, make_deps, route, search_table  # noqa: E402

Q = "How do I enable CORS?"


def parse_sse(text):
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
    from app.rag.graph.build import build_graph
    deps, _ = make_deps(search_table({Q: [("c1", .9)], f"{Q} (regarding: CORS)": [("c1", .9)]}),
                        route_question=[route("doc_question"), route("ambiguous")],
                        prepare_clarification='{"question": "Which topic?", "options": ["CORS", "Middleware"]}',
                        grade_documents=all_relevant, generate=["Use CORSMiddleware [1].", "Use CORS [1]."], check_grounding=grounded())
    app.state.agent_graph = build_graph(deps, MemorySaver())
    return TestClient(app)


def test_agentic_ask_threads_and_trace(client):
    r = client.post("/ask", json={"question": Q, "mode": "agentic", "thread_id": "abc"})
    assert r.headers["x-thread-id"] == "abc"
    events = parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert "node_start" in kinds and "node_end" in kinds and "token" in kinds and kinds[-1] == "final"
    final = events[-1][1]
    assert final["query_id"] and final["run_id"].startswith("abc:")
    assert client.post("/feedback", json={"query_id": final["query_id"], "rating": "up"}).status_code == 200   # logged like simple mode
    assert [t["id"] for t in client.get("/threads").json()["threads"]] == ["abc"]
    thread = client.get("/threads/abc").json()
    assert [m["role"] for m in thread["messages"]] == ["user", "assistant"] and thread["n_turns"] == 1 and len(thread["runs"]) == 1
    trace = client.get(f"/runs/{final['run_id']}/trace").json()
    assert trace["final"]["answer"] == "Use CORSMiddleware [1]." and trace["steps"]
    assert client.get("/runs/abc:999/trace").status_code == 404 and client.get("/runs/nocolon/trace").status_code == 422
    assert client.get("/threads/unknown").status_code == 404


def test_clarification_interrupt_and_resume(client):
    client.post("/ask", json={"question": Q, "mode": "agentic", "thread_id": "first"})          # consumes route #1
    events = parse_sse(client.post("/ask", json={"question": "set it up?", "mode": "agentic", "thread_id": "amb"}).text)
    assert events[-1][0] == "interrupt" and events[-1][1]["options"] == ["CORS", "Middleware"]
    assert client.get("/threads/amb").json()["pending_clarification"]["question"] == "Which topic?"
    done = parse_sse(client.post("/ask/resume", json={"thread_id": "amb", "choice": "CORS"}).text)
    assert done[-1][0] == "final" and done[-1][1]["clarified_with"] == "CORS"
    assert client.post("/ask/resume", json={"thread_id": "amb", "choice": "again"}).status_code == 409   # nothing pending any more


def test_agentic_unavailable_returns_503(client):
    from app.main import app
    app.state.agent_graph = None
    assert client.post("/ask", json={"question": Q, "mode": "agentic"}).status_code == 503
    assert client.get("/threads/x").status_code in (404, 503)
