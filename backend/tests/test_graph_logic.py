"""Node, edge and reducer tests. These need neither LangGraph nor a model."""
from app.config import settings
from app.rag.graph import edges
from app.rag.graph.llm import extract_json, structured
from app.rag.graph.nodes import Nodes
from app.rag.graph.run import initial_state, to_final
from app.rag.graph.schemas import Route
from app.rag.graph.state import merge_documents
from app.rag.prompts import ABSTAIN_MESSAGE
from tests.graph_fakes import all_irrelevant, all_relevant, grades, grounded, make_deps, passage, route, search_table


def doc(cid, score, attempt=0):
    return dict(passage(1, cid, score), attempt=attempt)


# ---------- reducers ----------
def test_merge_documents_dedupes_keeps_best_and_separates_attempts():
    merged = merge_documents([doc("a", 0.5), doc("b", 0.6)], [doc("a", 0.9), doc("c", 0.1), doc("a", 0.3, attempt=1)])
    by = {(d["attempt"], d["chunk_id"]): d["score"] for d in merged}
    assert by == {(0, "a"): 0.9, (0, "b"): 0.6, (0, "c"): 0.1, (1, "a"): 0.3}
    assert merge_documents(None, None) == []


# ---------- edges (pure) ----------
def test_route_target():
    t = edges.route_target
    assert t({"route": "small_talk"}) == "direct_reply" and t({"route": "off_topic"}) == "direct_reply"
    assert t({"route": "multi_part"}) == "decompose"
    assert t({"route": "follow_up", "messages": [{"role": "user", "content": "x"}]}) == "contextualize"
    assert t({"route": "follow_up", "messages": []}) == "retrieve"          # no history to resolve against
    assert t({"route": "doc_question"}) == "retrieve" and t({"route": "ambiguous"}) == "retrieve"


def test_retrieval_payloads():
    base = {"question": "q", "search_query": "sq", "retries": 1, "strategy": "B", "k": 4, "retrieval": "hybrid", "rerank": True}
    (p,) = edges.retrieval_payloads(base)
    assert p == {"query": "sq", "attempt": 1, "strategy": "B", "k": 4, "retrieval": "hybrid", "rerank": True}
    many = edges.retrieval_payloads({**base, "sub_queries": ["a", "b", "c"]})
    assert [x["query"] for x in many] == ["a", "b", "c"] and all(x["attempt"] == 1 for x in many)
    assert edges.retrieval_payloads({"question": "only"})[0]["query"] == "only"


def test_grade_target_and_loop_limits():
    ctx = [{"rank": 1}]
    assert edges.grade_target({"context": ctx, "retries": 0}) == "generate"
    assert edges.grade_target({"context": [], "retries": 0}) == "rewrite_query"
    assert edges.grade_target({"context": [], "retries": settings.max_rewrites - 1}) == "rewrite_query"
    assert edges.grade_target({"context": [], "retries": settings.max_rewrites}) == "abstain"      # limit reached -> never loops again
    assert edges.grade_target({"context": ctx, "retries": settings.max_rewrites}) == "generate"


def test_generate_and_grounding_targets():
    assert edges.generate_target({"abstained": True}) == "finalize"
    assert edges.generate_target({"abstained": False}) == "check_grounding"
    assert edges.grounding_target({"grounded": True, "regenerations": 0}) == "finalize"
    assert edges.grounding_target({"grounded": False, "regenerations": 0}) == "generate"
    assert edges.grounding_target({"grounded": False, "regenerations": settings.max_regenerations}) == "finalize"


# ---------- llm helpers ----------
def test_extract_json_and_structured_fallback():
    assert extract_json('Sure! ```json\n{"a": 1}\n``` done') == '{"a": 1}'
    deps, complete = make_deps(search_table({}), route_question=["not json at all", "still { broken"])
    fb = Route(type="doc_question", reason="fallback")
    obj, usage, ok = structured(deps, "sys\n\nTASK: route_question", "u", Route, fb)
    assert obj is fb and ok is False and usage["input_tokens"] == 20 and len(complete.log) == 2   # retried once, then fell back
    deps, _ = make_deps(search_table({}), route_question=["bad", route("multi_part")])
    obj, _, ok = structured(deps, "sys\n\nTASK: route_question", "u", Route, fb)
    assert ok and obj.type == "multi_part"                                                          # second attempt succeeded


# ---------- nodes ----------
def state(**kw):
    s = initial_state("How do I enable CORS?")
    s.update(kw)
    return s


def test_route_question_sets_fields_and_defaults_safely():
    deps, _ = make_deps(search_table({}), route_question=route("multi_part", "two asks"))
    u = Nodes(deps).route_question(state())
    assert u["route"] == "multi_part" and u["search_query"] == "How do I enable CORS?" and u["trace"][0]["node"] == "route_question"
    deps, _ = make_deps(search_table({}), route_question="garbage")
    u = Nodes(deps).route_question(state())
    assert u["route"] == "doc_question" and "fallback" in u["trace"][0]["summary"]


def test_retrieve_tags_documents_with_attempt_and_query():
    srch = search_table({"q1": [("c1", 0.9), ("c2", 0.4)]})
    deps, _ = make_deps(srch)
    u = Nodes(deps).retrieve({"query": "q1", "attempt": 2, "strategy": "A", "k": 5, "retrieval": "vector", "rerank": False})
    assert [(d["chunk_id"], d["attempt"], d["query"]) for d in u["documents"]] == [("c1", 2, "q1"), ("c2", 2, "q1")]
    assert u["top_score"] == 0.9 and set(u) == {"documents", "top_score", "trace"}     # only reducer keys: safe for parallel runs


def test_grade_documents_filters_current_attempt_and_renumbers():
    docs = [doc("old", 0.99, attempt=0), doc("a", 0.9, 1), doc("b", 0.7, 1), doc("c", 0.5, 1)]
    deps, _ = make_deps(search_table({}), grade_documents=grades(True, False, True))
    u = Nodes(deps).grade_documents(state(documents=docs, retries=1))
    assert [g["chunk_id"] for g in u["graded"]] == ["a", "b", "c"]                   # attempt-0 chunk ignored
    assert [(p["chunk_id"], p["rank"]) for p in u["context"]] == [("a", 1), ("c", 2)]  # ranks 1..n = citation numbers
    assert next(g for g in u["graded"] if g["chunk_id"] == "b")["reason"] == "off topic"   # dropped chunks keep their reason


def test_grade_documents_grader_failure_keeps_everything():
    deps, _ = make_deps(search_table({}), grade_documents=["nope", "nope"])
    u = Nodes(deps).grade_documents(state(documents=[doc("a", 0.9), doc("b", 0.8)]))
    assert len(u["context"]) == 2 and "unavailable" in u["trace"][0]["summary"]


def test_grade_documents_with_no_documents():
    deps, complete = make_deps(search_table({}))
    u = Nodes(deps).grade_documents(state())
    assert u["context"] == [] and u["graded"] == [] and complete.log == []             # no LLM call without passages


def test_rewrite_increments_retries_and_clears_subqueries():
    deps, complete = make_deps(search_table({}), rewrite_query='"CORSMiddleware allow_origins"\nextra line')
    graded = [dict(doc("a", .3), relevant=False, reason="about middleware in general")]
    u = Nodes(deps).rewrite_query(state(graded=graded, retries=0, search_query="cors", sub_queries=["x", "y"]))
    assert u["retries"] == 1 and u["search_query"] == "CORSMiddleware allow_origins" and u["sub_queries"] == []
    assert "about middleware in general" in complete.log[0][2]                         # grader reasons feed the rewrite


def test_generate_counts_regenerations_and_uses_strict_prompt():
    ctx = [dict(passage(1, "c1"), rank=1)]
    deps, complete = make_deps(search_table({}), generate=["First [1].", "Second [1]."])
    n = Nodes(deps)
    u1 = n.generate(state(context=ctx))
    assert u1["regenerations"] == 0 and [c["n"] for c in u1["citations"]] == [1] and u1["grounded"] is None
    u2 = n.generate(state(context=ctx, grounded=False, regenerations=0, unsupported_sentences=["bogus claim"]))
    assert u2["regenerations"] == 1 and "bogus claim" in complete.log[1][1]            # stricter prompt names the bad sentence
    assert "bogus claim" not in complete.log[0][1]


def test_generate_detects_model_abstention():
    deps, _ = make_deps(search_table({}), generate=ABSTAIN_MESSAGE)
    u = Nodes(deps).generate(state(context=[dict(passage(1, "c1"), rank=1)]))
    assert u["abstained"] and u["abstain_reason"] == "llm" and u["citations"] == []


def test_check_grounding_low_confidence_only_after_last_regeneration():
    bad = grounded(False, ["claim"])
    deps, _ = make_deps(search_table({}), check_grounding=[bad, bad])
    n = Nodes(deps)
    first = n.check_grounding(state(answer="A", regenerations=0, context=[dict(passage(1, "c"), rank=1)]))
    last = n.check_grounding(state(answer="A", regenerations=settings.max_regenerations, context=[dict(passage(1, "c"), rank=1)]))
    assert first["grounded"] is False and first["low_confidence"] is False
    assert last["low_confidence"] is True and last["unsupported_sentences"] == ["claim"]
    deps, _ = make_deps(search_table({}), check_grounding="garbage")
    u = Nodes(deps).check_grounding(state(answer="A"))
    assert u["grounded"] is True and u["grounding_verified"] is False                  # unverifiable is reported, not hidden


def test_abstain_and_finalize_and_direct_reply():
    deps, _ = make_deps(search_table({}), direct_reply="Hi! Ask me about FastAPI docs.")
    n = Nodes(deps)
    a = n.abstain(state(retries=2))
    assert a["answer"] == ABSTAIN_MESSAGE and a["abstained"] and a["abstain_reason"] == "no_relevant_passages"
    assert n.finalize(state(answer="X"))["messages"] == [{"role": "user", "content": "How do I enable CORS?"}, {"role": "assistant", "content": "X"}]
    d = n.direct_reply(state(route="small_talk"))
    assert d["abstained"] is False and d["context"] == []
    assert n.direct_reply(state(route="off_topic"))["abstain_reason"] == "off_topic"


def test_to_final_shapes_passages_for_answers_and_abstentions():
    ctx = [dict(passage(1, "c1", .9), rank=1, orig_rank=2)]
    graded = [dict(passage(2, "c1", .9), relevant=True), dict(passage(1, "c2", .4), relevant=False, reason="no")]
    f = to_final(state(context=ctx, graded=graded, answer="A [1]", citations=[{"n": 1}], llm_calls=[{"node": "x", "input_tokens": 5, "output_tokens": 2}]), 12.0)
    assert f["mode"] == "agentic" and len(f["passages"]) == 1 and [d["chunk_id"] for d in f["dropped"]] == ["c2"]
    assert f["usage"] == {"input_tokens": 5, "output_tokens": 2} and f["timings"]["total_ms"] == 12.0
    ab = to_final(state(context=[], graded=graded, abstained=True, answer=ABSTAIN_MESSAGE))
    assert [p["rank"] for p in ab["passages"]] == [1, 2] and ab["dropped"] == [] and ab["passages"][0]["score"] == .9


# ---------- Phase 10: clarification routing, per-turn reset, checkpointed input ----------
def test_ambiguous_asks_only_when_a_human_can_answer():
    t = edges.route_target
    assert t({"route": "ambiguous", "interactive": True}) == "prepare_clarification"
    assert t({"route": "ambiguous", "interactive": False}) == "retrieve"     # batch / eval runs cannot pause
    assert t({"route": "ambiguous"}) == "retrieve"


def test_reset_replaces_reducer_fields_but_normal_updates_still_merge():
    from app.rag.graph.state import Reset, _max, append
    assert append([1], [2]) == [1, 2] and append(None, [2]) == [2]
    assert append([1, 2, 3], Reset([])) == [] and append([1], Reset([9])) == [9]
    assert merge_documents([doc("old", .9)], Reset([])) == [] and [d["chunk_id"] for d in merge_documents([doc("old", .9)], Reset([doc("n", .1)]))] == ["n"]
    assert _max(0.9, 0.4) == 0.9 and _max(0.9, Reset(0.0)) == 0.0


def test_initial_state_for_a_persistent_thread():
    from app.rag.graph.state import Reset
    s = initial_state("q", interactive=True, checkpointed=True, turn_id="t1")
    assert "messages" not in s and s["turn_id"] == "t1" and s["interactive"] is True
    assert all(isinstance(s[k], Reset) for k in ("documents", "trace", "llm_calls", "top_score"))
    plain = initial_state("q", messages=[{"role": "user", "content": "x"}])
    assert plain["messages"] and plain["trace"] == [] and plain["interactive"] is False and plain["turn_id"]


def test_prepare_clarification_validates_options_and_falls_back():
    good = '{"question": "Which topic?", "options": ["CORS", " Middleware ", ""]}'
    deps, _ = make_deps(search_table({}), prepare_clarification=good)
    u = Nodes(deps).prepare_clarification(state(question="how do I set it up?"))
    assert u["clarification"] == {"question": "Which topic?", "options": ["CORS", "Middleware"]}
    for bad in ("garbage", '{"question": "Q?", "options": ["only one"]}'):
        deps, _ = make_deps(search_table({}), prepare_clarification=bad)
        u = Nodes(deps).prepare_clarification(state())
        assert len(u["clarification"]["options"]) >= 2 and u["clarification"]["question"]    # never an empty question
