"""End-to-end runs through the REAL compiled LangGraph, with a scripted fake LLM and fake search."""
import pytest

pytest.importorskip("langgraph")
from app.config import settings  # noqa: E402
from app.rag.graph.build import build_graph  # noqa: E402
from app.rag.graph.run import initial_state, run_agent  # noqa: E402
from app.rag.prompts import ABSTAIN_MESSAGE  # noqa: E402
from tests.graph_fakes import (all_irrelevant, all_relevant, grades, grounded, make_deps, route, search_table)  # noqa: E402

Q = "How do I enable CORS?"


def run(deps, question=Q, **kw):
    return run_agent(question, graph=build_graph(deps), **kw)


def nodes(final):
    return [t["node"] for t in final["trace"]]


def test_happy_path():
    deps, llm = make_deps(search_table({Q: [("c1", .9), ("c2", .8), ("c3", .4)]}),
                          route_question=route("doc_question"), grade_documents=grades(True, True, False),
                          generate="Use CORSMiddleware [1][2].", check_grounding=grounded())
    f = run(deps)
    assert not f["abstained"] and f["grounded"] is True and f["retries"] == 0 and f["regenerations"] == 0
    assert [c["n"] for c in f["citations"]] == [1, 2] and len(f["passages"]) == 2 and [d["chunk_id"] for d in f["dropped"]] == ["c3"]
    assert nodes(f) == ["route_question", "retrieve", "grade_documents", "generate", "check_grounding"]
    assert llm.tasks() == ["route_question", "grade_documents", "generate", "check_grounding"] and f["usage"]["input_tokens"] == 40


def test_rewrite_loop_recovers():
    srch = search_table({Q: [("bad", .3)], "CORSMiddleware allow_origins": [("c1", .9)]})
    deps, _ = make_deps(srch, route_question=route("doc_question"),
                        grade_documents=[grades(False), grades(True)], rewrite_query="CORSMiddleware allow_origins",
                        generate="Use allow_origins [1].", check_grounding=grounded())
    f = run(deps)
    assert f["retries"] == 1 and f["search_query"] == "CORSMiddleware allow_origins" and not f["abstained"]
    assert srch.calls == [Q, "CORSMiddleware allow_origins"]
    assert nodes(f) == ["route_question", "retrieve", "grade_documents", "rewrite_query", "retrieve", "grade_documents", "generate", "check_grounding"]
    assert [p["chunk_id"] for p in f["passages"]] == ["c1"]          # the failed round's chunk never leaks into the answer


def test_retries_exhausted_abstains_and_stops():
    srch = search_table({Q: [("x", .3)], "r1": [("y", .3)], "r2": [("z", .3)]})
    deps, llm = make_deps(srch, route_question=route("doc_question"), grade_documents=all_irrelevant, rewrite_query=["r1", "r2"])
    f = run(deps)
    assert f["abstained"] and f["abstain_reason"] == "no_relevant_passages" and f["answer"] == ABSTAIN_MESSAGE
    assert f["retries"] == settings.max_rewrites and "generate" not in llm.tasks()
    assert nodes(f).count("retrieve") == settings.max_rewrites + 1 and nodes(f)[-1] == "abstain"
    assert len(f["passages"]) >= 1                                    # closest passages are still shown


def test_multi_part_fans_out_in_parallel_and_dedupes():
    srch = search_table({"cors?": [("c1", .9), ("shared", .7)], "middleware?": [("shared", .8), ("m1", .6)]})
    deps, _ = make_deps(srch, route_question=route("multi_part"),
                        decompose='{"sub_queries": ["cors?", "middleware?", "cors?"]}',
                        grade_documents=all_relevant, generate="Both covered [1][2].", check_grounding=grounded())
    f = run(deps, question="How do I enable CORS and add middleware?")
    assert sorted(srch.calls) == ["cors?", "middleware?"] and f["sub_queries"] == ["cors?", "middleware?"]
    assert nodes(f).count("retrieve") == 2 and nodes(f).count("grade_documents") == 1   # grading waits for BOTH retrieves
    ids = [p["chunk_id"] for p in f["passages"]]
    assert sorted(ids) == ["c1", "m1", "shared"] and len(set(ids)) == len(ids)          # duplicate chunk merged
    assert [p["rank"] for p in f["passages"]] == [1, 2, 3] and f["passages"][0]["chunk_id"] == "c1"
    assert next(p for p in f["passages"] if p["chunk_id"] == "shared")["score"] == .8   # best score kept


def test_grounding_failure_regenerates_once_then_flags():
    deps, llm = make_deps(search_table({Q: [("c1", .9)]}), route_question=route("doc_question"), grade_documents=all_relevant,
                          generate=["Claim [1].", "Weaker claim [1]."], check_grounding=[grounded(False, ["Claim"]), grounded(False, ["Weaker claim"])])
    f = run(deps)
    assert llm.tasks().count("generate") == 2 and f["regenerations"] == 1 and f["low_confidence"] is True and f["grounded"] is False
    assert f["answer"] == "Weaker claim [1]." and f["unsupported_sentences"] == ["Weaker claim"]
    assert "Claim" in [sys_prompt for t, sys_prompt, _ in llm.log if t == "generate"][1]   # 2nd attempt got the strict addendum


def test_grounding_failure_then_success_is_not_low_confidence():
    deps, llm = make_deps(search_table({Q: [("c1", .9)]}), route_question=route("doc_question"), grade_documents=all_relevant,
                          generate=["Bad [1].", "Good [1]."], check_grounding=[grounded(False, ["Bad"]), grounded()])
    f = run(deps)
    assert f["regenerations"] == 1 and f["low_confidence"] is False and f["grounded"] is True and f["answer"] == "Good [1]."


def test_small_talk_and_off_topic_skip_retrieval():
    srch = search_table({})
    deps, llm = make_deps(srch, route_question=[route("small_talk"), route("off_topic")], direct_reply=["Hello! Ask me about FastAPI.", "That is outside the FastAPI docs."])
    a, b = run(deps, question="hi"), run(deps, question="what's the weather?")
    assert srch.calls == [] and nodes(a) == ["route_question", "direct_reply"]
    assert a["abstained"] is False and b["abstained"] is True and b["abstain_reason"] == "off_topic"


def test_follow_up_is_rewritten_with_history():
    standalone = "How do I add CORS middleware to FastAPI?"
    srch = search_table({standalone: [("c1", .9)]})
    deps, llm = make_deps(srch, route_question=route("follow_up"), contextualize=standalone, grade_documents=all_relevant,
                          generate="Use CORSMiddleware [1].", check_grounding=grounded())
    hist = [{"role": "user", "content": "What is CORS?"}, {"role": "assistant", "content": "A browser security rule."}]
    f = run(deps, question="and how do I add it?", messages=hist)
    assert srch.calls == [standalone] and f["search_query"] == standalone and nodes(f)[1] == "contextualize"
    gen_user = next(u for t, _, u in llm.log if t == "generate")
    assert f"Question: {standalone}" in gen_user                       # the answer is written for the standalone question
    # a "follow-up" with no history cannot be resolved: it is searched as typed
    deps2, llm2 = make_deps(search_table({"and how do I add it?": [("c1", .9)]}), route_question=route("follow_up"), grade_documents=all_relevant,
                            generate="x [1].", check_grounding=grounded())
    assert "contextualize" not in nodes(run(deps2, question="and how do I add it?"))


def test_messages_accumulate_for_memory():
    deps, _ = make_deps(search_table({Q: [("c1", .9)]}), route_question=route("doc_question"), grade_documents=all_relevant,
                        generate="Answer [1].", check_grounding=grounded())
    state = build_graph(deps).invoke(initial_state(Q, messages=[{"role": "user", "content": "earlier"}]))
    assert [m["content"] for m in state["messages"]] == ["earlier", Q, "Answer [1]."]


def test_unusable_llm_output_never_crashes_the_graph():
    deps, _ = make_deps(search_table({Q: [("c1", .9)]}), route_question="???", grade_documents="???", generate="Answer [1].", check_grounding="???")
    f = run(deps)
    assert f["route"] == "doc_question" and not f["abstained"] and f["grounded"] is True and f["grounding_verified"] is False
