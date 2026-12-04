"""Routing decisions. The *_target functions are pure (state in, node name out) so they are trivially testable;
the thin wrappers at the bottom adapt them to LangGraph. ALL loop limits come from config.py, so no cycle can run forever:
  rewrite loop        <= MAX_REWRITES   (grade_documents -> rewrite_query -> retrieve -> grade_documents)
  regeneration loop   <= MAX_REGENERATIONS (check_grounding -> generate)
"""
from app.config import settings


def route_target(state: dict) -> str:
    route = state.get("route")
    if route in ("small_talk", "off_topic"):
        return "direct_reply"
    if route == "follow_up" and state.get("messages"):
        return "contextualize"
    if route == "multi_part":
        return "decompose"
    if route == "ambiguous" and state.get("interactive") and settings.clarify_enabled:
        return "prepare_clarification"      # a human can answer: ask instead of guessing
    # doc_question, a follow-up with no history, and "ambiguous" when nobody can answer a question (batch / eval runs)
    return "retrieve"


def retrieval_payloads(state: dict) -> list[dict]:
    """One payload per search to run: one per sub-query, or a single one for the current search query."""
    queries = state.get("sub_queries") or [state.get("search_query") or state["question"]]
    return [{"query": q, "attempt": state.get("retries", 0), "strategy": state.get("strategy", "A"), "k": state.get("k", settings.top_k),
             "retrieval": state.get("retrieval", settings.retrieval_mode), "rerank": state.get("rerank", settings.rerank)}
            for q in queries]


def grade_target(state: dict) -> str:
    if len(state.get("context") or []) >= settings.min_relevant_chunks:
        return "generate"
    if state.get("retries", 0) < settings.max_rewrites:
        return "rewrite_query"
    return "abstain"


def generate_target(state: dict) -> str:
    return "finalize" if state.get("abstained") else "check_grounding"


def grounding_target(state: dict) -> str:
    if state.get("grounded", True):
        return "finalize"
    return "generate" if state.get("regenerations", 0) < settings.max_regenerations else "finalize"


# ---- LangGraph adapters ---------------------------------------------------------------------------
def _send():
    try:
        from langgraph.types import Send
    except ImportError:  # older releases
        from langgraph.constants import Send
    return Send


def send_retrievals(state: dict) -> list:
    """Fan out: one parallel `retrieve` task per payload (LangGraph's Send API)."""
    Send = _send()
    return [Send("retrieve", p) for p in retrieval_payloads(state)]


def after_route(state: dict):
    target = route_target(state)
    return send_retrievals(state) if target == "retrieve" else target
