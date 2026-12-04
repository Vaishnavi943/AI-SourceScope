"""Simple RAG pipeline: retrieve -> (abstain?) -> prompt -> stream answer -> citations.

Yields events:  retrieval (passages + decision) | token | final
Abstention has two layers:
  1. low_score: top similarity < ABSTAIN_THRESHOLD -> the LLM is never called.
  2. llm:       the LLM was told to reply with the exact abstain sentence if evidence is missing.
`search_fn` / `llm_fn` can be injected, which is how the tests run without a model or network.
"""
import re
import time
from typing import Callable, Iterator

from app.config import settings
from app.rag.prompts import ABSTAIN_MESSAGE, build_prompt

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _flat(s: str) -> str:
    return s.replace("\u2019", "'").lower()


def is_abstention(answer: str) -> bool:
    return "couldn't find enough information" in _flat(answer)


def extract_citations(answer: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Return (valid cited passage numbers in order of first use, invalid numbers)."""
    valid, invalid = [], []
    for m in CITE_RE.finditer(answer):
        for num in (int(x) for x in re.split(r"\s*,\s*", m.group(1))):
            bucket = valid if 1 <= num <= n_passages else invalid
            if num not in bucket:
                bucket.append(num)
    return valid, invalid


def ask_stream(question: str, strategy: str = "A", k: int | None = None,
               search_fn: Callable | None = None, llm_fn: Callable | None = None,
               retrieval: str | None = None, rerank: bool | None = None) -> Iterator[dict]:
    k = k or settings.top_k
    t_start = time.perf_counter()
    if search_fn is None:
        from app.rag.retriever import search as search_fn
    retrieval = retrieval or settings.retrieval_mode
    rerank = settings.rerank if rerank is None else rerank
    out = search_fn(question, strategy, k, retrieval=retrieval, rerank=rerank)
    passages = out["results"]
    # Abstention always uses the best VECTOR similarity, whatever the ranking mode (see retriever.py).
    top_score = out.get("top_score", passages[0]["score"] if passages else 0.0)
    timings = dict(out["timings"])
    low_score = not passages or top_score < settings.abstain_threshold

    yield {"event": "retrieval", "data": {
        "passages": passages, "top_score": top_score, "threshold": settings.abstain_threshold,
        "will_abstain": low_score, "timings": timings}}

    system, user = build_prompt(question, passages)
    answer, usage, reason, prompt = "", None, None, None
    gen_ms, first_token_ms = 0.0, None

    if low_score:
        answer, reason = ABSTAIN_MESSAGE, "low_score"   # LLM never called
    else:
        if llm_fn is None:
            from app.rag.generator import stream_completion as llm_fn
        prompt = {"system": system, "user": user}
        t_gen, parts = time.perf_counter(), []
        for ev in llm_fn(system, user):
            if ev["type"] == "token":
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - t_gen) * 1000, 1)
                parts.append(ev["text"])
                yield {"event": "token", "data": {"text": ev["text"]}}
            elif ev["type"] == "usage":
                usage = {"input_tokens": ev.get("input_tokens"), "output_tokens": ev.get("output_tokens")}
        gen_ms = round((time.perf_counter() - t_gen) * 1000, 1)
        answer = "".join(parts).strip()
        if is_abstention(answer):
            reason = "llm"

    abstained = reason is not None
    cited, invalid = ([], []) if abstained else extract_citations(answer, len(passages))
    by_n = {p["rank"]: p for p in passages}
    citations = [{"n": n, "chunk_id": by_n[n]["chunk_id"], "title": by_n[n]["title"], "url": by_n[n]["url"]} for n in cited]

    timings.update({"generate_ms": gen_ms, "first_token_ms": first_token_ms,
                    "total_ms": round((time.perf_counter() - t_start) * 1000, 1)})
    yield {"event": "final", "data": {
        "answer": answer, "citations": citations, "invalid_citations": invalid, "passages": passages,
        "abstained": abstained, "abstain_reason": reason, "top_score": top_score,
        "threshold": settings.abstain_threshold, "timings": timings, "usage": usage,
        "model": None if low_score else f"{settings.llm_provider}:{settings.llm_model}",
        "prompt": prompt, "strategy": strategy, "k": k,
        "retrieval": out.get("retrieval", retrieval), "rerank": out.get("rerank", rerank)}}


def ask_sync(question: str, strategy: str = "A", k: int | None = None, **kw) -> dict:
    """Run to completion and return the final payload (used by the evaluation scripts)."""
    final = {}
    for ev in ask_stream(question, strategy, k, **kw):
        if ev["event"] == "final":
            final = ev["data"]
    return final
