"""Streaming, memory, interrupts and replay through the compiled graph with a checkpointer (fake LLM, no network)."""
import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.rag.graph.build import build_graph  # noqa: E402
from app.rag.graph.history import build_trace, list_runs, parse_run_id  # noqa: E402
from app.rag.graph.run import initial_state  # noqa: E402
from app.rag.graph.stream import stream_agent  # noqa: E402
from tests.graph_fakes import all_relevant, grounded, make_deps, route, search_table  # noqa: E402

Q = "How do I enable CORS?"


def collect(graph, graph_input, thread_id="t1"):
    async def go():
        return [ev async for ev in stream_agent(graph, graph_input, thread_id)]
    return asyncio.run(go())


def first_input(question, **kw):
    return initial_state(question, interactive=True, checkpointed=True, **kw)


def happy_deps(**extra):
    table = {Q: [("c1", .9), ("c2", .8)], "How do I add CORS middleware?": [("c3", .9)]}
    return make_deps(search_table(table), route_question=route("doc_question"), grade_documents=all_relevant,
                     generate="Use CORSMiddleware [1].", check_grounding=grounded(), **extra)


def test_event_order_tokens_and_final():
    deps, _ = happy_deps()
    evs = collect(build_graph(deps, MemorySaver()), first_input(Q))
    kinds = [e["event"] for e in evs]
    assert kinds[0] == "node_start" and evs[0]["data"]["node"] == "route_question" and kinds[-1] == "final"
    started = set()
    for e in evs:                                              # every node_end is preceded by its node_start
        if e["event"] == "node_start":
            started.add(e["data"]["node"])
        if e["event"] == "node_end":
            assert e["data"]["node"] in started and e["data"]["summary"] and e["data"]["ms"] >= 0
    assert [e["data"]["node"] for e in evs if e["event"] == "node_end"] == ["route_question", "retrieve", "grade_documents", "generate", "check_grounding"]
    retrieve_start = next(e for e in evs if e["event"] == "node_start" and e["data"]["node"] == "retrieve")
    assert retrieve_start["data"]["detail"] == Q                # parallel tasks say WHAT they search
    tok = [i for i, e in enumerate(evs) if e["event"] == "token"]
    gen_end = next(i for i, e in enumerate(evs) if e["event"] == "node_end" and e["data"]["node"] == "generate")
    assert tok and max(tok) < gen_end and "".join(evs[i]["data"]["text"] for i in tok) == "Use CORSMiddleware [1]."
    final = evs[-1]["data"]
    assert final["thread_id"] == "t1" and final["run_id"].startswith("t1:") and final["answer"] == "Use CORSMiddleware [1]." and not final["abstained"]
    json.dumps(final)                                           # the whole payload must be JSON-serialisable for SSE


def test_clarification_pauses_then_resumes_without_repeating_work():
    srch = search_table({f"{Q} (regarding: CORS)": [("c1", .9)]})
    deps, llm = make_deps(srch, route_question=route("ambiguous"),
                          prepare_clarification='{"question": "Which topic?", "options": ["CORS", "Middleware"]}',
                          grade_documents=all_relevant, generate="Use CORSMiddleware [1].", check_grounding=grounded())
    graph = build_graph(deps, MemorySaver())
    paused = collect(graph, first_input(Q))
    assert paused[-1]["event"] == "interrupt" and "final" not in [e["event"] for e in paused]
    data = paused[-1]["data"]
    assert data["thread_id"] == "t1" and data["question"] == "Which topic?" and data["options"] == ["CORS", "Middleware"]
    assert srch.calls == []                                     # nothing was searched before the user answered
    done = collect(graph, Command(resume="CORS"))
    final = done[-1]["data"]
    assert done[-1]["event"] == "final" and final["clarified_with"] == "CORS" and final["route"] == "doc_question"
    assert srch.calls == [f"{Q} (regarding: CORS)"] and not final["abstained"]
    assert llm.tasks().count("prepare_clarification") == 1       # the LLM step was NOT re-run on resume
    end = next(e for e in done if e["event"] == "node_end" and e["data"]["node"] == "ask_clarification")
    assert end["data"]["summary"] == "User chose: CORS"


def test_non_interactive_ambiguous_does_not_pause():
    deps, _ = make_deps(search_table({Q: [("c1", .9)]}), route_question=route("ambiguous"), grade_documents=all_relevant,
                        generate="x [1].", check_grounding=grounded())
    evs = collect(build_graph(deps, MemorySaver()), initial_state(Q, interactive=False, checkpointed=True))
    assert [e["event"] for e in evs][-1] == "final" and "interrupt" not in [e["event"] for e in evs]


def test_thread_memory_and_per_turn_reset():
    # turn 1 is a doc question, turn 2 a follow-up (the router script is consumed in order)
    deps, llm = make_deps(search_table({Q: [("c1", .9)], "How do I add CORS middleware?": [("c3", .9)]}),
                          route_question=[route("doc_question"), route("follow_up")], contextualize="How do I add CORS middleware?",
                          grade_documents=all_relevant, generate=["First [1].", "Second [1]."], check_grounding=grounded())
    graph = build_graph(deps, MemorySaver())
    f1 = collect(graph, first_input(Q))[-1]["data"]
    f2 = collect(graph, first_input("and how do I add it?"))[-1]["data"]
    assert f2["search_query"] == "How do I add CORS middleware?" and "contextualize" in [t["node"] for t in f2["trace"]]
    assert [t["node"] for t in f2["trace"]][0] == "route_question" and len(f2["trace"]) == len(
        [t for t in f2["trace"] if t["ms"] is not None])                       # no turn-1 entries leaked into turn 2's trace
    assert [t["node"] for t in f1["trace"]] == ["route_question", "retrieve", "grade_documents", "generate", "check_grounding"]
    assert [t["node"] for t in f2["trace"]].count("retrieve") == 1 and f2["usage"]["input_tokens"] == 10 * len(f2["llm_calls"])
    assert [p["chunk_id"] for p in f2["passages"]] == ["c3"]                    # turn 1's documents were reset
    snap = asyncio.run(graph.aget_state({"configurable": {"thread_id": "t1"}}))
    assert [m["content"] for m in snap.values["messages"]] == [Q, "First [1].", "and how do I add it?", "Second [1]."]


def test_run_listing_and_trace_replay():
    deps, _ = make_deps(search_table({Q: [("c1", .9)], "Second?": [("c9", .9)]}), route_question=route("doc_question"),
                        grade_documents=all_relevant, generate=["A1 [1].", "A2 [1]."], check_grounding=grounded())
    graph = build_graph(deps, MemorySaver())
    r1 = collect(graph, first_input(Q))[-1]["data"]
    r2 = collect(graph, first_input("Second?"))[-1]["data"]

    async def go():
        return await list_runs(graph, "t1"), await build_trace(graph, r1["run_id"]), await build_trace(graph, r2["run_id"]), await build_trace(graph, "t1:999")
    runs, t1, t2, missing = asyncio.run(go())
    assert [r["question"] for r in runs] == ["Second?", Q] and runs[0]["run_id"] == r2["run_id"]
    assert t1["question"] == Q and t1["final"]["answer"] == "A1 [1]." and t2["final"]["answer"] == "A2 [1]."
    flat = [e["node"] for s in t1["steps"] for e in s["entries"]]
    assert flat == ["route_question", "retrieve", "grade_documents", "generate", "check_grounding"] == [t["node"] for t in t1["trace"]]
    assert t1["steps"][0]["state"]["route"] == "doc_question" and t1["steps"][-1]["state"]["n_relevant"] == 1
    assert t1["steps"][1]["state"]["n_documents"] == 1 and t1["steps"][-1]["state"]["answer"] == "A1 [1]."
    assert missing is None
    with pytest.raises(ValueError):
        parse_run_id("nocolon")
    assert parse_run_id("my-thread:42") == ("my-thread", "42")


def test_translator_with_a_fake_graph_covers_both_interrupt_shapes():
    class Fake:
        def __init__(self, chunks, snap): self.chunks, self.snap = chunks, snap
        async def astream(self, inp, config=None, stream_mode=None):
            for c in self.chunks: yield c
        async def aget_state(self, config): return self.snap
    intr = SimpleNamespace(value={"node": "ask_clarification", "question": "Which?", "options": ["a", "b"]})
    # shape 1: interrupt announced in the updates stream
    g1 = Fake([("custom", {"event": "node_start", "node": "route_question"}), ("updates", {"route_question": {"trace": [{"node": "route_question", "summary": "s", "ms": 1.0}]}}),
               ("updates", {"__interrupt__": (intr,)})], SimpleNamespace(values={}, next=("ask_clarification",), tasks=[], config={}))
    ev1 = collect(g1, {})
    assert [e["event"] for e in ev1] == ["node_start", "node_end", "interrupt"] and ev1[-1]["data"]["options"] == ["a", "b"]
    # shape 2: only the saved state says it is paused
    g2 = Fake([("updates", {"finalize": {"messages": []}})], SimpleNamespace(values={}, next=("ask_clarification",), tasks=[SimpleNamespace(interrupts=[intr])], config={}))
    ev2 = collect(g2, {})
    assert [e["event"] for e in ev2] == ["interrupt"] and ev2[0]["data"]["question"] == "Which?"      # finalize has no timeline row
