"""One method per graph node. Each takes the state, returns (partial_update, summary); the @traced decorator
turns that into a state update plus a {node, summary, ms} entry on the trace."""
import functools
import time
from typing import TypedDict

from app.config import settings
from app.rag.graph import prompts as P
from app.rag.graph.llm import Deps, structured
from app.rag.graph.schemas import Clarification, GradeList, Grounding, Route, SubQueries
from app.rag.pipeline import extract_citations, is_abstention
from app.rag.prompts import ABSTAIN_MESSAGE, build_prompt


class RetrievePayload(TypedDict):
    """What each parallel retrieve task receives via Send (NOT the full graph state)."""
    query: str
    attempt: int
    strategy: str
    k: int
    retrieval: str
    rerank: bool


def _stream_writer():
    """LangGraph's custom-stream writer, or None outside a streaming run (unit tests, plain invoke)."""
    try:
        from langgraph.config import get_stream_writer
        return get_stream_writer()
    except Exception:
        return None


def traced(fn):
    @functools.wraps(fn)
    def wrapper(self, state):
        t0 = time.perf_counter()
        w = _stream_writer()
        if w:   # "updates" only arrive AFTER a node finishes, so node_start travels on the custom stream
            w({"event": "node_start", "node": fn.__name__, **({"detail": state["query"]} if "query" in state else {})})
        update, summary = fn(self, state)
        update = dict(update)
        update["trace"] = [{"node": fn.__name__, "summary": summary, "ms": round((time.perf_counter() - t0) * 1000, 1)}]
        return update
    return wrapper


def format_history(messages: list[dict] | None, window: int, limit: int = 400) -> str:
    msgs = (messages or [])[-window:]
    return "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:limit]}" for m in msgs)


def _first_line(text: str) -> str:
    """First non-empty line of a model reply, without surrounding quotes."""
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip().strip('"\'').strip()
    return ""


def _call(node: str, usage: dict | None) -> dict:
    return {"node": node, "input_tokens": (usage or {}).get("input_tokens"), "output_tokens": (usage or {}).get("output_tokens")}


class Nodes:
    def __init__(self, deps: Deps):
        self.deps = deps

    def _token_writer(self):
        """Where answer tokens go: an injected callback (tests), else the live stream if there is one."""
        if self.deps.on_token:
            return self.deps.on_token
        w = _stream_writer()
        return (lambda t: w({"token": t})) if w else None

    def _complete(self, task: str, system: str, user: str, max_tokens: int | None = None, on_token=None):
        return self.deps.complete(f"{system}\n\nTASK: {task}", user, max_tokens, on_token)

    def _structured(self, task: str, system: str, user: str, schema, fallback, max_tokens: int = 500):
        return structured(self.deps, f"{system}\n\nTASK: {task}", user, schema, fallback, max_tokens)

    # ---- routing and query preparation ------------------------------------------------------------
    @traced
    def route_question(self, state):
        history = format_history(state.get("messages"), settings.history_window)
        user = f"Conversation so far:\n{history or '(none)'}\n\nLatest user message: {state['question']}"
        fallback = Route(type="doc_question", reason="router output unusable; treating as a document question")
        route, usage, ok = self._structured("route_question", P.ROUTER_SYSTEM, user, Route, fallback, 200)
        return ({"route": route.type, "route_reason": route.reason, "search_query": state["question"],
                 "standalone": state["question"], "sub_queries": [], "llm_calls": [_call("route_question", usage)]},
                f"{route.type}: {route.reason}" + ("" if ok else " (fallback)"))

    @traced
    def direct_reply(self, state):
        off = state.get("route") == "off_topic"
        text, usage = self._complete("direct_reply", P.OFF_TOPIC_SYSTEM if off else P.SMALL_TALK_SYSTEM, state["question"], 200)
        return ({"answer": text, "citations": [], "invalid_citations": [], "context": [], "graded": [], "grounded": None,
                 "abstained": off, "abstain_reason": "off_topic" if off else None, "low_confidence": False,
                 "llm_calls": [_call("direct_reply", usage)]},
                "Declined: outside the FastAPI docs" if off else "Replied without searching")

    @traced
    def contextualize(self, state):
        history = format_history(state.get("messages"), settings.history_window)
        user = f"Conversation:\n{history}\n\nLatest user message: {state['question']}"
        text, usage = self._complete("contextualize", P.CONTEXTUALIZE_SYSTEM, user, 150)
        q = _first_line(text) or state["question"]
        return {"search_query": q, "standalone": q, "llm_calls": [_call("contextualize", usage)]}, f"Standalone question: {q}"

    @traced
    def decompose(self, state):
        subs_obj, usage, ok = self._structured("decompose", P.DECOMPOSE_SYSTEM, state["question"], SubQueries, SubQueries(), 300)
        subs = []
        for s in subs_obj.sub_queries:
            s = s.strip()
            if s and s not in subs:
                subs.append(s)
        subs = subs[:settings.max_subqueries]
        if len(subs) < 2:   # really a single question: search it as one
            subs = []
        return ({"sub_queries": subs, "llm_calls": [_call("decompose", usage)]},
                f"Split into {len(subs)} sub-queries: " + " | ".join(subs) if subs else "Treated as a single question")

    @traced
    def prepare_clarification(self, state):
        """LLM step. Kept separate from the interrupt node: a node RESTARTS from its first line when resumed,
        so an LLM call placed before interrupt() would be paid for twice."""
        history = format_history(state.get("messages"), settings.history_window)
        user = f"Conversation so far:\n{history or '(none)'}\n\nVague user message: {state['question']}"
        fallback = Clarification(**P.FALLBACK_CLARIFICATION)
        c, usage, ok = self._structured("prepare_clarification", P.CLARIFY_SYSTEM, user, Clarification, fallback, 300)
        options = [o.strip() for o in c.options if o.strip()][:4]
        if not c.question.strip() or len(options) < 2:
            c, options = fallback, list(fallback.options)
        return ({"clarification": {"question": c.question.strip(), "options": options}, "llm_calls": [_call("prepare_clarification", usage)]},
                f"Needs clarification: {c.question.strip()}")

    @traced
    def ask_clarification(self, state):
        """Human-in-the-loop. interrupt() pauses the whole graph (state is saved by the checkpointer) and hands the
        payload to the caller. When POST /ask/resume sends Command(resume=choice), this node runs again from the top and
        interrupt() returns `choice`. Nothing before it may have side effects."""
        from langgraph.types import interrupt
        c = state.get("clarification") or dict(P.FALLBACK_CLARIFICATION)
        choice = str(interrupt({"node": "ask_clarification", **c}) or "").strip()
        clarified = f"{state['question']} (regarding: {choice})" if choice else state["question"]
        return ({"route": "doc_question", "clarified_with": choice, "search_query": clarified, "standalone": clarified, "sub_queries": []},
                f"User chose: {choice or '(nothing)'}")

    # ---- retrieval and grading --------------------------------------------------------------------
    @traced
    def retrieve(self, payload: RetrievePayload):
        out = self.deps.search(payload["query"], payload["strategy"], payload["k"],
                               retrieval=payload["retrieval"], rerank=payload["rerank"])
        docs = [dict(d, attempt=payload["attempt"], query=payload["query"]) for d in out["results"]]
        top = out.get("top_score", docs[0]["score"] if docs else 0.0)
        # Only keys with reducers are written here: several retrieve tasks run in the same step.
        return ({"documents": docs, "top_score": top},
                f"Retrieved {len(docs)} passages for \"{payload['query'][:70]}\" (top {top:.2f})")

    @traced
    def grade_documents(self, state):
        docs = sorted((d for d in state.get("documents", []) if d.get("attempt", 0) == state.get("retries", 0)),
                      key=lambda d: -d["score"])
        to_grade, overflow = docs[:settings.max_grade_chunks], docs[settings.max_grade_chunks:]
        graded, calls, ok = [], [], True
        if to_grade:
            blocks = "\n\n".join(f'<passage id="{i}">\n{d["text"]}\n</passage>' for i, d in enumerate(to_grade, start=1))
            q = state.get("standalone") or state["question"]
            result, usage, ok = self._structured("grade_documents", P.GRADER_SYSTEM, f"Question: {q}\n\nPassages:\n{blocks}",
                                                 GradeList, GradeList(), 80 + 60 * len(to_grade))
            calls.append(_call("grade_documents", usage))
            by_n = {g.passage: g for g in result.grades}
            for i, d in enumerate(to_grade, start=1):
                g = by_n.get(i)
                if not ok:
                    relevant, reason = True, "grader unavailable: kept"     # never drop evidence because the grader failed
                elif g is None:
                    relevant, reason = False, "not graded"
                else:
                    relevant, reason = g.relevant, g.reason
                graded.append(dict(d, relevant=relevant, reason=reason))
        graded += [dict(d, relevant=False, reason="over the grading limit") for d in overflow]
        kept = sorted((g for g in graded if g["relevant"]), key=lambda g: -g["score"])[:settings.max_context_chunks]
        context = [dict(g, rank=i, orig_rank=g["rank"]) for i, g in enumerate(kept, start=1)]   # ranks 1..n = citation numbers
        return ({"graded": graded, "context": context, "llm_calls": calls},
                f"Graded: {len(context)}/{len(graded)} relevant" + ("" if ok else " (grader unavailable, kept all)"))

    @traced
    def rewrite_query(self, state):
        why = "; ".join(g["reason"] for g in state.get("graded", []) if not g["relevant"] and g.get("reason")) or "none given"
        user = (f"User question: {state.get('standalone') or state['question']}\nPrevious search query: {state.get('search_query')}\n"
                f"Why the results were not relevant: {why}")
        text, usage = self._complete("rewrite_query", P.REWRITE_SYSTEM, user, 100)
        q = _first_line(text) or state.get("search_query") or state["question"]
        retries = state.get("retries", 0) + 1
        return ({"search_query": q, "sub_queries": [], "retries": retries, "llm_calls": [_call("rewrite_query", usage)]},
                f"Rewrote query (attempt {retries}): {q}")

    # ---- answering and verification ---------------------------------------------------------------
    @traced
    def generate(self, state):
        ctx = state.get("context") or []
        # A previous verdict of grounded=False means we are now regenerating.
        regens = state.get("regenerations", 0) + (1 if state.get("grounded") is False else 0)
        system, user = build_prompt(state.get("standalone") or state["question"], ctx)
        if regens > 0:
            bullets = "\n".join(f"- {s}" for s in (state.get("unsupported_sentences") or ["(not specified)"]))
            system += P.STRICT_ADDENDUM.format(sentences=bullets)
        text, usage = self._complete("generate", system, user, None, on_token=self._token_writer())
        abstained = is_abstention(text)
        cited, invalid = ([], []) if abstained else extract_citations(text, len(ctx))
        by_n = {p["rank"]: p for p in ctx}
        citations = [{"n": n, "chunk_id": by_n[n]["chunk_id"], "title": by_n[n]["title"], "url": by_n[n]["url"]} for n in cited]
        return ({"answer": text, "citations": citations, "invalid_citations": invalid, "abstained": abstained,
                 "abstain_reason": "llm" if abstained else None, "grounded": None, "low_confidence": False,
                 "regenerations": regens, "llm_calls": [_call("generate", usage)]},
                ("Model declined: not enough information" if abstained else f"Answered with {len(citations)} citation(s)")
                + (" (stricter retry)" if regens else ""))

    @traced
    def check_grounding(self, state):
        ctx = state.get("context") or []
        blocks = "\n\n".join(f'<passage id="{p["rank"]}">\n{p["text"]}\n</passage>' for p in ctx)
        fallback = Grounding(grounded=True, unsupported_sentences=[])
        g, usage, ok = self._structured("check_grounding", P.GROUNDING_SYSTEM, f"Passages:\n{blocks}\n\nAnswer:\n{state.get('answer', '')}",
                                        Grounding, fallback, 600)
        # After the last allowed regeneration, an unsupported answer is returned but flagged.
        low = (not g.grounded) and state.get("regenerations", 0) >= settings.max_regenerations
        n = len(g.unsupported_sentences)
        summary = ("Grounding check passed" if g.grounded else f"{n} unsupported sentence(s)" + (": flagged low confidence" if low else ""))
        if not ok:
            summary = "Grounding check unavailable (answer left unverified)"
        return ({"grounded": g.grounded, "grounding_verified": ok, "unsupported_sentences": g.unsupported_sentences,
                 "low_confidence": low, "llm_calls": [_call("check_grounding", usage)]}, summary)

    @traced
    def abstain(self, state):
        return ({"answer": ABSTAIN_MESSAGE, "abstained": True, "abstain_reason": "no_relevant_passages", "citations": [],
                 "invalid_citations": [], "grounded": None, "low_confidence": False},
                f"No relevant passages after {state.get('retries', 0)} rewrite(s): abstaining")

    def finalize(self, state):
        """Remember this exchange (not shown on the timeline). With a checkpointer this is the chat memory."""
        return {"messages": [{"role": "user", "content": state["question"]},
                             {"role": "assistant", "content": state.get("answer", "")}]}
