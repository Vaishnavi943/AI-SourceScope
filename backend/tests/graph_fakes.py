"""Fakes so the agent graph runs without a model or network."""
import json
import re

from app.rag.graph.llm import Deps


def passage(rank, cid, score=0.8, text="some text", doc="d", sec="Sec"):
    return {"rank": rank, "chunk_id": cid, "score": score, "distance": round(1 - score, 4), "text": text, "doc_id": doc,
            "title": f"Doc {doc}", "url": f"https://x/{cid}", "section_heading": sec, "section_path": sec, "strategy": "A"}


def search_table(table):
    """table: query -> [(chunk_id, score), ...]. Unknown queries return nothing. `.calls` records every query."""
    calls = []

    def search(query, strategy, k, retrieval=None, rerank=None):
        calls.append(query)
        hits = table.get(query, [])
        res = [passage(i + 1, cid, sc) for i, (cid, sc) in enumerate(hits[:k])]
        return {"results": res, "timings": {"total_ms": 1.0}, "top_score": res[0]["score"] if res else 0.0}
    search.calls = calls
    return search


def scripted_llm(**scripts):
    """scripts: task -> str | list[str] (consumed in order) | callable(user) -> str. `.log` = [(task, system, user)]."""
    log = []

    def complete(system, user, max_tokens=None, on_token=None):
        task = re.search(r"TASK: (\w+)", system).group(1)
        log.append((task, system, user))
        h = scripts[task]
        out = h(user) if callable(h) else (h.pop(0) if isinstance(h, list) else h)
        if on_token and task == "generate":
            on_token(out)
        return out, {"input_tokens": 10, "output_tokens": 5}
    complete.log = log
    complete.tasks = lambda: [t for t, _, _ in log]
    return complete


def make_deps(search, **scripts):
    complete = scripted_llm(**scripts)
    return Deps(search=search, complete=complete), complete


def route(kind, reason="r"):
    return json.dumps({"type": kind, "reason": reason})


def grades(*flags):
    return json.dumps({"grades": [{"passage": i, "relevant": f, "reason": "yes" if f else "off topic"} for i, f in enumerate(flags, start=1)]})


def all_irrelevant(user):
    n = user.count("<passage id=")
    return grades(*[False] * n)


def all_relevant(user):
    n = user.count("<passage id=")
    return grades(*[True] * n)


def grounded(ok=True, bad=()):
    return json.dumps({"grounded": ok, "unsupported_sentences": list(bad)})
