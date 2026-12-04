from app.rag.pipeline import ask_stream, ask_sync, extract_citations, is_abstention
from app.rag.prompts import ABSTAIN_MESSAGE, build_prompt


def P(rank, score, text="some text"):
    return {"rank": rank, "chunk_id": f"A-d-{rank:04d}", "score": score, "text": text, "doc_id": "d",
            "title": "Doc", "url": f"https://x/{rank}", "section_heading": "Sec", "section_path": "Sec", "strategy": "A"}


def fake_search(scores):
    return lambda q, s, k, **kw: {"results": [P(i + 1, sc) for i, sc in enumerate(scores)],
                            "timings": {"embed_ms": 1.0, "search_ms": 2.0}}


def fake_llm(*chunks, usage=(10, 5)):
    def run(system, user):
        for c in chunks:
            yield {"type": "token", "text": c}
        yield {"type": "usage", "input_tokens": usage[0], "output_tokens": usage[1]}
    return run


def boom(system, user):
    raise AssertionError("LLM must not be called")


def test_extract_citations():
    assert extract_citations("A [1]. B [2][3]. C [1, 3].", 3) == ([1, 2, 3], [])
    assert extract_citations("X [4] Y [0] Z [2]", 3) == ([2], [4, 0])
    assert extract_citations("no cites", 3) == ([], [])


def test_is_abstention():
    assert is_abstention(ABSTAIN_MESSAGE)
    assert is_abstention("I couldn\u2019t find enough information in the documents to answer this.")
    assert not is_abstention("Use Query(max_length=50) [1].")


def test_prompt_numbers_passages():
    system, user = build_prompt("Q?", [P(1, .9, "alpha"), P(2, .8, "beta")])
    assert '<passage id="1"' in user and '<passage id="2"' in user and user.endswith("Question: Q?")
    assert ABSTAIN_MESSAGE in system


def test_low_score_abstains_without_llm():
    evs = list(ask_stream("q", "A", 3, search_fn=fake_search([0.1, 0.05]), llm_fn=boom))
    assert [e["event"] for e in evs] == ["retrieval", "final"]
    f = evs[-1]["data"]
    assert f["abstained"] and f["abstain_reason"] == "low_score" and f["answer"] == ABSTAIN_MESSAGE
    assert f["citations"] == [] and len(f["passages"]) == 2 and f["prompt"] is None and f["timings"]["generate_ms"] == 0.0


def test_answer_with_citations_and_events():
    evs = list(ask_stream("q", "B", 3, search_fn=fake_search([0.9, 0.8]), llm_fn=fake_llm("Use Query ", "[1]. Also [2][9].")))
    assert [e["event"] for e in evs] == ["retrieval", "token", "token", "final"]
    f = evs[-1]["data"]
    assert not f["abstained"] and f["answer"] == "Use Query [1]. Also [2][9]."
    assert [c["n"] for c in f["citations"]] == [1, 2] and f["invalid_citations"] == [9]
    assert f["usage"] == {"input_tokens": 10, "output_tokens": 5} and f["strategy"] == "B"
    assert f["prompt"]["user"].startswith("Passages:") and f["timings"]["first_token_ms"] is not None


def test_llm_abstains():
    f = ask_sync("q", "A", 3, search_fn=fake_search([0.9]), llm_fn=fake_llm(ABSTAIN_MESSAGE))
    assert f["abstained"] and f["abstain_reason"] == "llm" and f["citations"] == []


# ---------- abstention boundaries ----------
def _final(top, n=2, **kw):
    search = lambda q, s, k, **o: {"results": [P(i + 1, top) for i in range(n)], "timings": {}, **kw}   # noqa: E731
    return ask_sync("q", "A", 3, search_fn=search, llm_fn=fake_llm("Use it [1]."))


def test_score_exactly_at_the_threshold_still_answers():
    from app.config import settings
    f = _final(settings.abstain_threshold)              # the rule is `score < threshold`, so equality is allowed through
    assert not f["abstained"] and f["answer"] == "Use it [1]."
    assert _final(settings.abstain_threshold - 0.01)["abstain_reason"] == "low_score"


def test_no_passages_at_all_abstains_without_the_llm():
    out = list(ask_stream("q", "A", 3, search_fn=lambda q, s, k, **o: {"results": [], "timings": {}}, llm_fn=boom))
    f = out[-1]["data"]
    assert f["abstained"] and f["abstain_reason"] == "low_score" and f["top_score"] == 0.0 and f["passages"] == []


def test_abstention_uses_the_vector_top_score_even_when_rerank_puts_a_weaker_passage_first():
    weak_first = [P(1, 0.2), P(2, 0.9)]                 # a reranker promoted the 0.2 passage
    ok = ask_sync("q", "A", 3, search_fn=lambda q, s, k, **o: {"results": weak_first, "timings": {}, "top_score": 0.9}, llm_fn=fake_llm("Yes [1]."))
    assert not ok["abstained"] and ok["top_score"] == 0.9
    strong_first = [P(1, 0.9), P(2, 0.1)]
    no = ask_sync("q", "A", 3, search_fn=lambda q, s, k, **o: {"results": strong_first, "timings": {}, "top_score": 0.1}, llm_fn=boom)
    assert no["abstained"] and no["abstain_reason"] == "low_score"


def test_threshold_is_configurable():
    from app.config import settings
    old = settings.abstain_threshold
    settings.abstain_threshold = 0.95
    try:
        assert _final(0.9)["abstained"]
        settings.abstain_threshold = 0.5
        assert not _final(0.9)["abstained"]
    finally:
        settings.abstain_threshold = old
