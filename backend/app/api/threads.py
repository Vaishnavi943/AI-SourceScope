from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from app.db.session import get_thread_row, list_threads
from app.rag.graph.build import export_mermaid
from app.rag.graph.history import build_trace, list_runs, parse_run_id
from app.rag.graph.stream import pending_interrupt, thread_config

router = APIRouter(tags=["threads"])


def _graph(request: Request):
    g = getattr(request.app.state, "agent_graph", None)
    if g is None:
        raise HTTPException(status_code=503, detail="Agentic mode is unavailable: the LangGraph checkpointer did not start.")
    return g


@router.get("/threads")
async def threads():
    """Conversation list for the sidebar (newest first)."""
    return {"threads": await run_in_threadpool(list_threads)}


@router.get("/threads/{thread_id}")
async def thread(thread_id: str, request: Request):
    """One conversation: its messages (from the checkpointer), finished runs, and any pending clarification."""
    row = await run_in_threadpool(get_thread_row, thread_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown thread '{thread_id}'")
    graph = _graph(request)
    snap = await graph.aget_state(thread_config(thread_id))
    return {**row, "messages": (snap.values or {}).get("messages", []), "pending_clarification": pending_interrupt(snap),
            "runs": await list_runs(graph, thread_id)}


@router.get("/runs/{run_id}/trace")
async def run_trace(run_id: str, request: Request):
    """Node-by-node replay of one finished run, rebuilt from checkpoint history. run_id = <thread_id>:<checkpoint_id>."""
    try:
        parse_run_id(run_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    trace = await build_trace(_graph(request), run_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"No saved run '{run_id}'")
    return trace


@router.get("/graph/mermaid")
def graph_mermaid():
    """The compiled graph as Mermaid text (for the About page)."""
    try:
        return {"mermaid": export_mermaid()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Cannot draw the graph: {e}") from e
