from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


def _now() -> datetime:
    return datetime.now(timezone.utc)


class QueryLog(SQLModel, table=True):
    """One row per /ask call. JSON-ish fields are stored as text for simplicity."""
    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=_now)
    question: str
    strategy: str
    k: int
    top_score: float
    abstained: bool
    abstain_reason: Optional[str] = None
    answer: str
    citations: str          # JSON
    passages: str           # JSON
    timings: str            # JSON
    usage: Optional[str] = None   # JSON
    model: Optional[str] = None
    prompt: Optional[str] = None  # JSON {system, user}; kept for debug replay


class Feedback(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=_now)
    query_id: int = Field(index=True, foreign_key="querylog.id")
    rating: str             # "up" | "down"
    tag: Optional[str] = None      # "wrong_passage" | "misread_passage" | "other"
    comment: Optional[str] = None


class EvalRun(SQLModel, table=True):
    """Filled in by the answer-evaluation phase."""
    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=_now)
    kind: str
    strategy: str
    result_path: str
    summary: str            # JSON


class Thread(SQLModel, table=True):
    """Index of chat threads for the sidebar. The conversation itself lives in the LangGraph checkpointer."""
    id: str = Field(primary_key=True)
    title: str
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
    n_turns: int = 0
