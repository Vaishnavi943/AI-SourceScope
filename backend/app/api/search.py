from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.retriever import search as run_search

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    strategy: Literal["A", "B"] = "A"
    k: int = Field(default=5, ge=1, le=20)
    retrieval: Literal["vector", "hybrid"] | None = None   # None = server default (RETRIEVAL_MODE)
    rerank: bool | None = None                             # None = server default (RERANK)


class SearchResult(BaseModel):
    rank: int
    chunk_id: str
    score: float
    distance: float
    text: str
    doc_id: str
    title: str
    url: str
    section_heading: str
    section_path: str
    strategy: str
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    strategy: str
    k: int
    top_score: float | None
    retrieval: str
    rerank: bool
    results: list[SearchResult]
    timings: dict[str, float]


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    # Plain `def` (not async): FastAPI runs it in a worker thread, so the slow, blocking
    # embedding call doesn't freeze the server's event loop.
    try:
        out = run_search(req.query.strip(), req.strategy, req.k, req.retrieval, req.rerank)
    except Exception as e:  # missing index, model mismatch, etc.
        raise HTTPException(status_code=503, detail=f"Search unavailable: {e}") from e
    results = out["results"]
    return SearchResponse(
        query=req.query, strategy=req.strategy, k=req.k,
        top_score=out.get("top_score", results[0]["score"] if results else None),
        retrieval=out.get("retrieval", "vector"), rerank=out.get("rerank", False),
        results=results, timings=out["timings"],
    )
