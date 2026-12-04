"""The graph's shared state. Every node reads it and returns a PARTIAL update (only the keys it changes).

Keys with a reducer (Annotated[..., fn]) are MERGED instead of overwritten. They are exactly the keys that
parallel retrieve tasks write to at the same time:
  documents  - merged and de-duplicated, so several sub-queries can retrieve in parallel
  trace      - appended, so every node adds one timeline entry
  top_score  - max
  llm_calls  - appended (token usage per call, for cost evaluation)
  messages   - appended (chat history; the checkpointer makes it persistent in Phase 10)
"""
import operator
from typing import Annotated, TypedDict


class Reset:
    """Wrap a value to REPLACE a reducer field instead of merging into it. Needed once state persists across turns
    (checkpointer): without it `trace`, `documents`, ... would keep growing with every question in a thread."""
    def __init__(self, value):
        self.value = value


def append(old: list | None, new) -> list:
    if isinstance(new, Reset):
        return list(new.value or [])
    return (old or []) + (new or [])


def merge_documents(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """De-duplicate by (attempt, chunk_id), keeping the best score. `attempt` = which rewrite round retrieved it,
    so passages from an earlier, failed search never mix into the current one."""
    out: dict[tuple, dict] = {}
    if isinstance(new, Reset):
        old, new = [], new.value
    for d in (old or []) + (new or []):
        key = (d.get("attempt", 0), d["chunk_id"])
        if key not in out or d["score"] > out[key]["score"]:
            out[key] = d
    return list(out.values())


def _max(a: float | None, b: float | None) -> float:
    if isinstance(b, Reset):
        return b.value or 0.0
    return max(a or 0.0, b or 0.0)


class AgentState(TypedDict, total=False):
    # input
    question: str                                   # the user's message, as typed
    messages: Annotated[list[dict], operator.add]   # prior turns: [{"role": "user"|"assistant", "content": ...}]
    strategy: str                                   # chunking A or B
    k: int
    retrieval: str                                  # vector | hybrid
    rerank: bool
    # routing / query preparation
    route: str                                      # doc_question|follow_up|multi_part|small_talk|off_topic|ambiguous
    route_reason: str
    search_query: str                               # the query currently being searched (may be rewritten)
    standalone: str                                 # the user's question made self-contained (used to answer)
    sub_queries: list[str]                          # for multi-part questions
    # retrieval and grading
    documents: Annotated[list[dict], merge_documents]
    graded: list[dict]                              # this round's chunks + relevant: bool + reason (kept AND dropped)
    context: list[dict]                             # the relevant chunks the answer is built from, ranks 1..n
    retries: int                                    # rewrite rounds so far (max MAX_REWRITES)
    top_score: Annotated[float, _max]               # best vector similarity seen
    # answer
    answer: str
    citations: list[dict]
    invalid_citations: list[int]
    regenerations: int                              # grounding retries so far (max MAX_REGENERATIONS)
    grounded: bool | None                           # None = not checked yet
    grounding_verified: bool                        # False if the verifier's output could not be parsed
    unsupported_sentences: list[str]
    low_confidence: bool
    abstained: bool
    abstain_reason: str | None
    # observability
    trace: Annotated[list[dict], append]            # [{node, summary, ms}] for the UI timeline
    llm_calls: Annotated[list[dict], append]        # [{node, input_tokens, output_tokens}]
    # per-turn bookkeeping (Phase 10)
    turn_id: str                                    # identifies one question/answer turn inside a thread
    interactive: bool                               # True only when a human can answer a clarification (needs a checkpointer)
    clarification: dict | None                      # {"question": ..., "options": [...]} shown to the user
    clarified_with: str | None                      # what the user answered
