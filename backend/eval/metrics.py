"""Pure functions for retrieval evaluation (no ML imports, so they are easy to unit test).

DEFINITIONS
- Doc hit:     a retrieved chunk comes from one of the gold documents (lenient).
- Section hit: doc hit AND the chunk sits under one of the gold section headings (strict).
  Several gold docs / sections are "any of": one match is enough.
- Hit@k:       fraction of answerable questions with a hit in the top k results.
- MRR@N:       mean of 1/rank of the first hit (0 if no hit within N results).
- Abstention:  we abstain when top_score < threshold. Correct abstention = unanswerable
  question abstained on. False abstention = answerable question abstained on.
"""
import re

HEAD_LINE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def as_list(x) -> list:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def doc_hit(chunk: dict, gold_docs) -> bool:
    return chunk["doc_id"] in set(as_list(gold_docs))


def chunk_section_candidates(chunk: dict) -> list[str]:
    cands = [chunk.get("section_heading", "")] + str(chunk.get("section_path", "")).split(" > ")
    cands += HEAD_LINE.findall(chunk.get("text", ""))  # headings that appear inside the chunk
    return [n for n in (norm(c) for c in cands) if n]


def section_hit(chunk: dict, gold_docs, gold_sections) -> bool:
    if not doc_hit(chunk, gold_docs):
        return False
    golds = [g for g in (norm(x) for x in as_list(gold_sections)) if g]
    if not golds:
        return False
    cands = chunk_section_candidates(chunk)
    return any(g == c or g in c for g in golds for c in cands)


def first_rank(results: list[dict], predicate) -> int | None:
    for r in results:
        if predicate(r):
            return r["rank"]
    return None


def retrieval_metrics(records: list[dict], ks=(1, 3, 5), mrr_cutoff=10) -> dict:
    """records: answerable questions only, each with rank_doc / rank_section (int or None)."""
    n = len(records)
    out: dict = {"n_answerable": n}
    for level in ("doc", "section"):
        ranks = [r[f"rank_{level}"] for r in records]
        for k in ks:
            out[f"hit@{k}_{level}"] = (sum(1 for x in ranks if x is not None and x <= k) / n) if n else 0.0
        out[f"mrr@{mrr_cutoff}_{level}"] = (
            sum(1 / x for x in ranks if x is not None and x <= mrr_cutoff) / n if n else 0.0
        )
    return out


def threshold_sweep(answerable_scores: list[float], unanswerable_scores: list[float], step=0.01) -> list[dict]:
    rows = []
    for i in range(0, int(round(1 / step)) + 1):
        t = round(i * step, 4)
        fa = sum(s < t for s in answerable_scores) / len(answerable_scores) if answerable_scores else 0.0
        ca = sum(s < t for s in unanswerable_scores) / len(unanswerable_scores) if unanswerable_scores else 0.0
        rows.append({"threshold": t, "false_abstain": fa, "correct_abstain": ca, "balanced": (ca + (1 - fa)) / 2})
    return rows


def suggest_thresholds(sweep: list[dict], max_false_abstain=0.10) -> dict:
    balanced = sorted(sweep, key=lambda r: (-r["balanced"], r["false_abstain"], r["threshold"]))[0]
    ok = [r for r in sweep if r["false_abstain"] <= max_false_abstain]
    constrained = sorted(ok, key=lambda r: (-r["correct_abstain"], r["false_abstain"], r["threshold"]))[0] if ok else None
    return {"balanced": balanced, "constrained": constrained, "max_false_abstain": max_false_abstain}


def histogram(scores: list[float], width=0.05) -> list[int]:
    bins = int(round(1 / width))
    counts = [0] * bins
    for s in scores:
        counts[min(bins - 1, max(0, int(s / width)))] += 1
    return counts
