import json
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.api.limits import enforce_rate_limit
from app.db.session import get_thread_row, log_query, touch_thread
from app.rag.generator import LLMConfigError, llm_hint
from app.rag.graph.run import initial_state
from app.rag.graph.stream import pending_interrupt, stream_agent, thread_config
from app.rag.pipeline import ask_stream

router = APIRouter(tags=["ask"])
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    strategy: Literal["A", "B"] = "A"
    k: int = Field(default=settings.top_k, ge=1, le=20)
    retrieval: Literal["vector", "hybrid"] | None = None
    rerank: bool | None = None
    mode: Literal["simple", "agentic"] = "simple"
    thread_id: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")  # agentic only: conversation memory


class ResumeRequest(BaseModel):
    thread_id: str = Field(max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    choice: str = Field(min_length=1, max_length=500)


def sse(event: str, data: dict) -> str:
    """Server-Sent Events frame:  event: <name>\\ndata: <json>\\n\\n"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def error_payload(e: Exception, **extra) -> dict:
    """What the browser shows when a run fails. A missing API key gets a plain-English fix instead of a class name."""
    if isinstance(e, LLMConfigError):
        return {"message": llm_hint(), "code": "llm_not_configured", **extra}
    return {"message": f"{e.__class__.__name__}: {e}", **extra}


def _agent_graph(request: Request):
    graph = getattr(request.app.state, "agent_graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Agentic mode is unavailable: the LangGraph checkpointer did not start (see server log).")
    return graph


async def agentic_events(graph, graph_input, thread_id: str, question: str, req_model: str):
    """Stream the agent; log the finished turn; keep the thread index current."""
    try:
        async for ev in stream_agent(graph, graph_input, thread_id):
            data = ev["data"]
            if ev["event"] == "final":
                data["model"] = req_model
                data.setdefault("prompt", None)   # agent runs have several prompts; the trace is stored by the checkpointer
                data["query_id"] = await run_in_threadpool(log_query, question, data)   # same table as simple mode -> /feedback works
                await run_in_threadpool(touch_thread, thread_id, question, True)
            yield sse(ev["event"], data)
    except Exception as e:
        yield sse("error", error_payload(e, thread_id=thread_id))


@router.post("/ask")
async def ask(req: AskRequest, request: Request) -> StreamingResponse:
    """simple:  retrieval -> token* -> final.
    agentic: node_start / node_end / token ... then final, or `interrupt` when the agent needs a clarification (answer it with
    POST /ask/resume). On failure sends an `error` event (a stream cannot change its HTTP status midway)."""
    question = req.question.strip()
    enforce_rate_limit(request, 4 if req.mode == "agentic" else 1)   # no-op unless RATE_LIMIT_PER_HOUR / DAILY_REQUEST_CAP are set

    if req.mode == "agentic":
        graph = _agent_graph(request)
        thread_id = req.thread_id or uuid.uuid4().hex
        await run_in_threadpool(touch_thread, thread_id, question)
        state = initial_state(question, req.strategy, None, req.k, req.retrieval, req.rerank, interactive=True, checkpointed=True)
        model = f"{settings.llm_provider}:{settings.llm_model}"
        return StreamingResponse(agentic_events(graph, state, thread_id, question, model), media_type="text/event-stream",
                                 headers={**SSE_HEADERS, "X-Thread-Id": thread_id})

    def events():
        try:
            for ev in ask_stream(question, req.strategy, req.k, retrieval=req.retrieval, rerank=req.rerank):
                if ev["event"] == "final":
                    ev["data"]["query_id"] = log_query(question, ev["data"])
                yield sse(ev["event"], ev["data"])
        except Exception as e:
            yield sse("error", error_payload(e))

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/ask/resume")
async def ask_resume(req: ResumeRequest, request: Request) -> StreamingResponse:
    """Answer a clarification: continues the paused graph exactly where it stopped, with the user's choice."""
    from langgraph.types import Command
    enforce_rate_limit(request, 3)
    graph = _agent_graph(request)
    snap = await graph.aget_state(thread_config(req.thread_id))
    if pending_interrupt(snap) is None:
        raise HTTPException(status_code=409, detail="This thread has no pending clarification.")
    question = (snap.values or {}).get("question", "")
    model = f"{settings.llm_provider}:{settings.llm_model}"
    return StreamingResponse(agentic_events(graph, Command(resume=req.choice), req.thread_id, question, model),
                             media_type="text/event-stream", headers={**SSE_HEADERS, "X-Thread-Id": req.thread_id})
