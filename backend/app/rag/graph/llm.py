"""LLM access for the graph, behind two small callables so tests can inject fakes (no network, no model).

  Deps.search(query, strategy, k, retrieval=, rerank=) -> {"results": [...], "timings": {...}, "top_score": float}
  Deps.complete(system, user, max_tokens=None, on_token=None) -> (text, usage)

`structured()` asks for JSON, validates it with Pydantic, retries once, then returns a SAFE FALLBACK instead of
raising, so a malformed model reply can never crash or loop the graph.
"""
import json
from dataclasses import dataclass
from typing import Callable, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class Deps:
    search: Callable
    complete: Callable
    on_token: Callable[[str], None] | None = None   # Phase 10 streams answer tokens through this


def extract_json(text: str) -> str:
    """Models sometimes wrap JSON in prose or code fences: take the outermost {...}."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return text[start:end + 1]


def _add(a: dict | None, b: dict | None) -> dict | None:
    if a is None or b is None:
        return a or b
    return {k: (a.get(k) or 0) + (b.get(k) or 0) for k in ("input_tokens", "output_tokens")}


def structured(deps: Deps, system: str, user: str, schema: Type[T], fallback: T, max_tokens: int = 500) -> tuple[T, dict | None, bool]:
    """Return (parsed object, token usage, ok). ok=False means the fallback was used."""
    usage, err = None, ""
    for attempt in range(2):
        prompt = user if attempt == 0 else f"{user}\n\nYour previous reply was not valid JSON for the schema ({err}). Reply with ONLY the JSON object."
        text, u = deps.complete(system, prompt, max_tokens)
        usage = _add(usage, u)
        try:
            return schema.model_validate_json(extract_json(text)), usage, True
        except ValueError as e:   # pydantic.ValidationError is a ValueError subclass
            err = str(e).replace("\n", " ")[:120]
    return fallback, usage, False


def default_deps() -> Deps:
    from app.rag.generator import stream_completion
    from app.rag.retriever import search

    def complete(system: str, user: str, max_tokens: int | None = None, on_token=None):
        parts, usage = [], None
        for ev in stream_completion(system, user, max_tokens):
            if ev["type"] == "token":
                parts.append(ev["text"])
                if on_token:
                    on_token(ev["text"])
            elif ev["type"] == "usage":
                usage = {"input_tokens": ev.get("input_tokens"), "output_tokens": ev.get("output_tokens")}
        return "".join(parts).strip(), usage

    return Deps(search=search, complete=complete)
