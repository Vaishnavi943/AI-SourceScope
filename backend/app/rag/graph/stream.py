"""Turn a LangGraph run into the SSE events the website consumes. Pure async generator (no FastAPI), so it is testable
with any graph object that offers astream() and aget_state().

Events yielded: {"event": ..., "data": {...}}
  node_start  {node, detail?}            custom stream: sent when a node begins (updates only arrive after a node ends)
  token       {text}                     custom stream: answer tokens from `generate`
  node_end    {node, summary, ms}        from the "updates" stream
  interrupt   {thread_id, node, question, options}   the graph paused and waits for POST /ask/resume
  final       {...to_final fields, thread_id, run_id}

WHY "custom" AND NOT "messages": stream_mode="messages" only streams tokens from LangChain chat-model objects. Our nodes call
the provider SDKs directly (one wrapper for Claude / OpenAI / Groq), so they push tokens through get_stream_writer() instead.
If `generate` runs twice (regeneration after a failed grounding check) the stream carries two answers: clients reset the
answer text on each new node_start for `generate`.
"""
import time
from typing import AsyncIterator

from app.config import settings
from app.rag.graph.run import to_final


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.graph_recursion_limit}


def _interrupt_value(obj):
    """An Interrupt (or a tuple/list of them) -> its payload."""
    if isinstance(obj, (tuple, list)):
        obj = obj[0] if obj else None
    return getattr(obj, "value", obj)


def pending_interrupt(snapshot):
    for task in getattr(snapshot, "tasks", None) or ():
        for i in getattr(task, "interrupts", None) or ():
            return _interrupt_value(i)
    return None


def checkpoint_id(snapshot) -> str | None:
    return ((getattr(snapshot, "config", None) or {}).get("configurable") or {}).get("checkpoint_id")


async def stream_agent(graph, graph_input, thread_id: str) -> AsyncIterator[dict]:
    config, t0, interrupted = thread_config(thread_id), time.perf_counter(), None
    async for mode, chunk in graph.astream(graph_input, config=config, stream_mode=["updates", "custom"]):
        if mode == "custom" and isinstance(chunk, dict):
            if "token" in chunk:
                yield {"event": "token", "data": {"text": chunk["token"]}}
            elif chunk.get("event") == "node_start":
                yield {"event": "node_start", "data": {k: v for k, v in chunk.items() if k != "event"}}
        elif mode == "updates" and isinstance(chunk, dict):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupted = _interrupt_value(update)
                    continue
                trace = (update or {}).get("trace") if isinstance(update, dict) else None
                if trace and isinstance(trace, list):     # finalize has no trace entry and no timeline row
                    yield {"event": "node_end", "data": {"node": node, "summary": trace[0]["summary"], "ms": trace[0]["ms"]}}
    snap = await graph.aget_state(config)
    payload = interrupted if interrupted is not None else pending_interrupt(snap)
    if payload is not None:
        yield {"event": "interrupt", "data": {"thread_id": thread_id, **(payload if isinstance(payload, dict) else {"question": str(payload)})}}
        return
    final = to_final(snap.values, round((time.perf_counter() - t0) * 1000, 1))
    cid = checkpoint_id(snap)
    final.update(thread_id=thread_id, run_id=f"{thread_id}:{cid}" if cid else None)
    yield {"event": "final", "data": final}
