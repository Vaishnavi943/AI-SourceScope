from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.db.session import add_feedback

router = APIRouter(tags=["feedback"])


class FeedbackRequest(BaseModel):
    query_id: int
    rating: Literal["up", "down"]
    tag: Literal["wrong_passage", "misread_passage", "other"] | None = None
    comment: str | None = Field(default=None, max_length=1000)


@router.post("/feedback")
def feedback(req: FeedbackRequest):
    fid = add_feedback(req.query_id, req.rating, req.tag, req.comment)
    if fid is None:
        raise HTTPException(status_code=404, detail=f"Unknown query_id {req.query_id}")
    return {"id": fid}
