import json

from fastapi import APIRouter, HTTPException

from app.config import settings

router = APIRouter(tags=["eval"])


def _summaries():
    return sorted(settings.eval_results_dir.glob("*_eval_summary.json"))


@router.get("/eval/runs")
def list_runs():
    return {"runs": [f.name.split("_eval_summary")[0] for f in _summaries()]}


@router.get("/eval/ablation")
def eval_ablation():
    """Latest hybrid / reranker comparison written by eval/run_retrieval_ablation.py."""
    files = sorted(settings.eval_results_dir.glob("*_ablation.json"))
    if not files:
        raise HTTPException(status_code=404, detail="No ablation results yet. Run: python eval/run_retrieval_ablation.py")
    return json.loads(files[-1].read_text(encoding="utf-8"))


@router.get("/eval/results")
def eval_results(ts: str | None = None):
    """The saved evaluation summary (latest by default). Numbers come only from the eval scripts."""
    files = [f for f in _summaries() if ts is None or f.name.startswith(ts)]
    if not files:
        raise HTTPException(status_code=404, detail="No evaluation results yet. Run: python eval/run_answer_eval.py analyze")
    return json.loads(files[-1].read_text(encoding="utf-8"))
