"""Run the agent and shape its result like the simple pipeline's `final` payload (plus agent extras)."""
import time
import uuid

from app.config import settings
from app.rag.graph.state import Reset


def initial_state(question: str, strategy: str = "A", messages: list[dict] | None = None, k: int | None = None,
                  retrieval: str | None = None, rerank: bool | None = None, interactive: bool = False,
                  checkpointed: bool = False, turn_id: str | None = None) -> dict:
    """Every per-turn field is reset here. checkpointed=True is for a thread whose state persists: `messages` is then
    left out (the thread already holds the history) and reducer fields are wrapped in Reset so they start empty."""
    s = {"question": question, "messages": messages or [], "strategy": strategy, "k": k or settings.top_k,
            "retrieval": retrieval or settings.retrieval_mode, "rerank": settings.rerank if rerank is None else rerank,
            "route": "", "route_reason": "", "search_query": "", "standalone": question, "sub_queries": [],
            "documents": [], "graded": [], "context": [], "retries": 0, "top_score": 0.0,
            "answer": "", "citations": [], "invalid_citations": [], "regenerations": 0, "grounded": None,
            "grounding_verified": True, "unsupported_sentences": [], "low_confidence": False,
            "abstained": False, "abstain_reason": None, "trace": [], "llm_calls": [],
         "turn_id": turn_id or uuid.uuid4().hex, "interactive": interactive, "clarification": None, "clarified_with": None}
    if checkpointed:
        s.pop("messages")
        s.update(documents=Reset([]), trace=Reset([]), llm_calls=Reset([]), top_score=Reset(0.0))
    return s


def to_final(state: dict, total_ms: float | None = None, include_retrieved: bool = False) -> dict:
    ctx, graded = state.get("context") or [], state.get("graded") or []
    if ctx:
        passages, dropped = ctx, [g for g in graded if not g["relevant"]]
    else:   # abstained or direct reply: show the closest passages that were found, renumbered 1..n
        closest = sorted(graded, key=lambda g: -g["score"])[:state.get("k", settings.top_k)]
        passages, dropped = [dict(g, rank=i, orig_rank=g["rank"]) for i, g in enumerate(closest, start=1)], []
    calls = state.get("llm_calls") or []
    usage = {"input_tokens": sum(c.get("input_tokens") or 0 for c in calls), "output_tokens": sum(c.get("output_tokens") or 0 for c in calls)}
    return {
        "mode": "agentic", "answer": state.get("answer", ""), "citations": state.get("citations", []),
        "invalid_citations": state.get("invalid_citations", []), "passages": passages, "dropped": dropped,
        "abstained": state.get("abstained", False), "abstain_reason": state.get("abstain_reason"),
        "low_confidence": state.get("low_confidence", False), "grounded": state.get("grounded"),
        "grounding_verified": state.get("grounding_verified", True), "unsupported_sentences": state.get("unsupported_sentences", []),
        "route": state.get("route"), "route_reason": state.get("route_reason"), "search_query": state.get("search_query"),
        "sub_queries": state.get("sub_queries", []), "retries": state.get("retries", 0), "regenerations": state.get("regenerations", 0),
        "top_score": state.get("top_score", 0.0), "trace": state.get("trace", []), "llm_calls": calls, "usage": usage,
        "timings": {"total_ms": total_ms, "llm_calls": len(calls)}, "strategy": state.get("strategy"), "k": state.get("k"),
        "retrieval": state.get("retrieval"), "rerank": state.get("rerank"),
        "clarified_with": state.get("clarified_with"), "turn_id": state.get("turn_id"),
        # every chunk retrieved in every round (evaluation only: it is large and the UI does not need it)
        **({"retrieved": state.get("documents", [])} if include_retrieved else {}),
    }


def run_agent(question: str, strategy: str = "A", messages: list[dict] | None = None, k: int | None = None,
              retrieval: str | None = None, rerank: bool | None = None, graph=None, include_retrieved: bool = False) -> dict:
    if graph is None:
        from app.rag.graph.build import get_graph
        graph = get_graph()
    t0 = time.perf_counter()
    state = graph.invoke(initial_state(question, strategy, messages, k, retrieval, rerank),
                         config={"recursion_limit": settings.graph_recursion_limit})
    return to_final(state, round((time.perf_counter() - t0) * 1000, 1), include_retrieved)
