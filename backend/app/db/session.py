import json
from functools import lru_cache
from pathlib import Path

from sqlmodel import Session, SQLModel, create_engine

from app.config import settings


@lru_cache
def get_engine():
    db_file = settings.sqlite_url.replace("sqlite:///", "", 1)
    Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: FastAPI serves requests from a thread pool.
    return create_engine(settings.sqlite_url, connect_args={"check_same_thread": False})


def init_db() -> None:
    from app.db import models  # noqa: F401  (registers the tables)
    SQLModel.metadata.create_all(get_engine())


def log_query(question: str, final: dict) -> int:
    from app.db.models import QueryLog
    row = QueryLog(
        question=question, strategy=final["strategy"], k=final["k"], top_score=final["top_score"],
        abstained=final["abstained"], abstain_reason=final["abstain_reason"], answer=final["answer"],
        citations=json.dumps(final["citations"]), passages=json.dumps(final["passages"]),
        timings=json.dumps(final["timings"]), usage=json.dumps(final["usage"]) if final["usage"] else None,
        model=final["model"], prompt=json.dumps(final["prompt"]) if final["prompt"] else None,
    )
    with Session(get_engine()) as s:
        s.add(row)
        s.commit()
        s.refresh(row)
        return row.id


def add_feedback(query_id: int, rating: str, tag: str | None, comment: str | None) -> int | None:
    """Returns the feedback id, or None if the query does not exist."""
    from app.db.models import Feedback, QueryLog
    with Session(get_engine()) as s:
        if s.get(QueryLog, query_id) is None:
            return None
        fb = Feedback(query_id=query_id, rating=rating, tag=tag, comment=comment)
        s.add(fb)
        s.commit()
        s.refresh(fb)
        return fb.id


def touch_thread(thread_id: str, title: str, finished_turn: bool = False) -> None:
    """Create the thread row on first use; bump updated_at (and the turn count when a turn finished)."""
    from datetime import datetime, timezone
    from app.db.models import Thread
    with Session(get_engine()) as s:
        t = s.get(Thread, thread_id)
        if t is None:
            t = Thread(id=thread_id, title=title[:80])
        t.updated_at = datetime.now(timezone.utc)
        if finished_turn:
            t.n_turns += 1
        s.add(t)
        s.commit()


def list_threads(limit: int = 100) -> list[dict]:
    from sqlmodel import select
    from app.db.models import Thread
    with Session(get_engine()) as s:
        rows = s.exec(select(Thread).order_by(Thread.updated_at.desc()).limit(limit)).all()
        return [{"id": t.id, "title": t.title, "created_at": t.created_at.isoformat(), "updated_at": t.updated_at.isoformat(),
                 "n_turns": t.n_turns} for t in rows]


def get_thread_row(thread_id: str) -> dict | None:
    from app.db.models import Thread
    with Session(get_engine()) as s:
        t = s.get(Thread, thread_id)
        return None if t is None else {"id": t.id, "title": t.title, "created_at": t.created_at.isoformat(),
                                       "updated_at": t.updated_at.isoformat(), "n_turns": t.n_turns}
