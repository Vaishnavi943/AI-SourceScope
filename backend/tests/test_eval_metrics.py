from eval.metrics import (first_rank, histogram, retrieval_metrics, section_hit, doc_hit,
                          suggest_thresholds, threshold_sweep)


def chunk(doc, heading, text="x", path=None, rank=1):
    return {"doc_id": doc, "section_heading": heading, "section_path": path or heading, "text": text, "rank": rank}


def test_doc_and_section_hits():
    c = chunk("cors", "Use CORSMiddleware")
    assert doc_hit(c, "cors") and doc_hit(c, ["x", "cors"]) and not doc_hit(c, "dependencies")
    assert section_hit(c, "cors", ["use corsmiddleware"])
    assert not section_hit(c, "cors", ["Origin"])
    assert not section_hit(c, "dependencies", ["Use CORSMiddleware"])        # wrong doc
    assert section_hit(chunk("a", "Parent", "## Child\ntext"), "a", ["Child"])  # heading inside chunk text
    assert section_hit(chunk("a", "Child", path="Top > Child"), "a", ["Top"])   # parent in section_path


def test_ranks_and_metrics():
    res = [dict(chunk("x", "h"), rank=1), dict(chunk("y", "h"), rank=2), dict(chunk("z", "h"), rank=3)]
    assert first_rank(res, lambda r: r["doc_id"] == "y") == 2
    assert first_rank(res, lambda r: r["doc_id"] == "q") is None
    recs = [{"rank_doc": 1, "rank_section": 1}, {"rank_doc": 4, "rank_section": None},
            {"rank_doc": None, "rank_section": None}, {"rank_doc": 2, "rank_section": 2}]
    m = retrieval_metrics(recs)
    assert m["hit@1_doc"] == 0.25 and m["hit@3_doc"] == 0.5 and m["hit@5_doc"] == 0.75
    assert abs(m["mrr@10_doc"] - (1 + 0.25 + 0 + 0.5) / 4) < 1e-9
    assert m["hit@5_section"] == 0.5


def test_threshold_and_histogram():
    ans, unans = [0.8, 0.7, 0.9, 0.6], [0.2, 0.3, 0.5, 0.65]
    sweep = threshold_sweep(ans, unans)
    s = suggest_thresholds(sweep)
    b = s["balanced"]
    assert 0.5 < b["threshold"] <= 0.6 and b["false_abstain"] == 0 and b["correct_abstain"] == 0.75
    assert s["constrained"]["false_abstain"] <= 0.10
    h = histogram([0.0, 0.04, 0.05, 0.99, 1.0])
    assert h[0] == 2 and h[1] == 1 and h[19] == 2 and sum(h) == 5
