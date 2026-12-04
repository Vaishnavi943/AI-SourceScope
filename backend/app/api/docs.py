import json

from fastapi import APIRouter, HTTPException, Query

from app.config import settings
from app.ingest.loader import load_sources

router = APIRouter(tags=["documents"])


def _chunk_count(strategy: str) -> dict[str, int]:
    """Chunks per doc, read from the jsonl written by build_index.py."""
    path = settings.chunks_dir / f"chunks_{strategy}.jsonl"
    counts: dict[str, int] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)["doc_id"]
                counts[d] = counts.get(d, 0) + 1
    return counts


@router.get("/documents")
def list_documents():
    counts = {s: _chunk_count(s) for s in ("A", "B")}
    docs = []
    for src in load_sources():
        meta_path = settings.raw_dir / f"{src['doc_id']}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        docs.append({
            "doc_id": src["doc_id"], "title": src["title"], "url": src["url"],
            "n_chars": meta.get("n_chars", 0), "n_headings": len(meta.get("headings", [])),
            "chunks": {s: counts[s].get(src["doc_id"], 0) for s in ("A", "B")},
        })
    return {"count": len(docs), "documents": docs}


@router.get("/documents/{doc_id}/chunks")
def document_chunks(doc_id: str, strategy: str = Query("A", pattern="^[AB]$"), limit: int = Query(500, ge=1, le=2000)):
    """Chunks of one document for the Library page (read from the jsonl written by build_index.py)."""
    if doc_id not in {s["doc_id"] for s in load_sources()}:
        raise HTTPException(status_code=404, detail=f"Unknown document '{doc_id}'")
    path = settings.chunks_dir / f"chunks_{strategy}.jsonl"
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"No chunks for strategy {strategy}. Run: python scripts/build_index.py")
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["doc_id"] == doc_id:
                chunks.append(c)
    return {"doc_id": doc_id, "strategy": strategy, "count": len(chunks), "chunks": chunks[:limit]}
