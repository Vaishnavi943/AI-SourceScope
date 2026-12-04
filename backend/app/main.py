"""FastAPI entry point.  Run from backend/:  uvicorn app.main:app --reload --port 8000"""
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import ask, docs, eval as eval_api, feedback, search, threads
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.db.session import init_db
    init_db()  # create SQLite tables if missing
    # Warm the embedding model so the first search isn't slow. Failure is non-fatal.
    try:
        from app.rag.embeddings import get_embedder
        get_embedder()
    except Exception as e:
        print(f"[startup] embedder not preloaded: {e}")
    # Agentic mode: LangGraph compiled with a persistent checkpointer (per-thread memory, pause/resume, replay).
    app.state.agent_graph = None
    async with AsyncExitStack() as stack:
        try:
            from app.rag.graph.build import build_graph
            from app.rag.graph.checkpoint import open_checkpointer, setup_tracing
            if setup_tracing():
                print("[startup] LangSmith tracing enabled")
            app.state.agent_graph = build_graph(checkpointer=await stack.enter_async_context(open_checkpointer()))
        except Exception as e:
            print(f"[startup] agentic mode disabled: {e.__class__.__name__}: {e}")
        yield


app = FastAPI(title="SourceScope API", version="1.0.0", lifespan=lifespan)

# CORS: the browser blocks the React dev server (localhost:5173) from calling this API
# (localhost:8000) unless the API says that origin is allowed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(docs.router)
app.include_router(ask.router)
app.include_router(feedback.router)
app.include_router(eval_api.router)
app.include_router(threads.router)


@app.get("/health")
def health():
    from app.rag.generator import llm_status
    return {"status": "ok", "embedding": settings.embedding_id, "agentic": getattr(app.state, "agent_graph", None) is not None,
            "llm": llm_status()}
