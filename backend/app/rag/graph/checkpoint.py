"""Where the agent's per-thread memory lives. The checkpointer saves the full graph state after EVERY step, keyed by
thread_id. That gives us: conversation memory, pause/resume (interrupts), crash recovery, and the step-by-step history used
for run replay.

CHECKPOINTER=sqlite (default, a file)  |  postgres (production, DATABASE_URL)  |  memory (tests; lost on restart)
"""
import os
from contextlib import asynccontextmanager

from app.config import settings


def setup_tracing() -> bool:
    """LangSmith reads plain environment variables; our .env is only read by pydantic, so export them here."""
    if not (settings.langsmith_tracing and settings.langsmith_api_key):
        return False
    for key, val in {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": settings.langsmith_api_key,
                     "LANGSMITH_PROJECT": settings.langsmith_project, "LANGCHAIN_TRACING_V2": "true",   # older releases
                     "LANGCHAIN_API_KEY": settings.langsmith_api_key, "LANGCHAIN_PROJECT": settings.langsmith_project}.items():
        os.environ.setdefault(key, val)
    return True


@asynccontextmanager
async def open_checkpointer():
    kind = settings.checkpointer.lower()
    if kind == "memory":
        from langgraph.checkpoint.memory import MemorySaver
        yield MemorySaver()
    elif kind == "sqlite":
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
            yield saver
    elif kind == "postgres":
        if not settings.database_url:
            raise RuntimeError("CHECKPOINTER=postgres needs DATABASE_URL")
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        async with AsyncPostgresSaver.from_conn_string(settings.database_url) as saver:
            await saver.setup()   # creates the checkpoint tables on first run
            yield saver
    else:
        raise RuntimeError(f"Unknown CHECKPOINTER '{settings.checkpointer}' (use sqlite, postgres or memory)")
