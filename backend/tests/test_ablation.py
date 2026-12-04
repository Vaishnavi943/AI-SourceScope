from eval.ablation import compare, flips, recommend, summarize, verdict


def R(config, hit1, hit3, hit5, mrr, ms):
    return {"config": config, "hit@1": hit1, "hit@3": hit3, "hit@5": hit5, "mrr@10": mrr, "hit@5_doc": hit5, "mrr@10_doc": mrr,
            "mean_ms": ms, "p95_ms": ms * 1.5}


def test_verdict_thresholds():
    assert verdict(0.05, 0.0) == "better" and verdict(0.2, 0.10) == "better"
    assert verdict(-0.05, 0.0) == "worse" and verdict(-0.2, -0.10) == "worse"
    assert verdict(0.01, 0.05) == "no clear difference" and verdict(0.0, 0.0) == "no clear difference"
    assert verdict(0.10, -0.10) == "mixed" and verdict(-0.10, 0.10) == "mixed"
    assert verdict(0.0, 0.10) == "mixed"   # Hit@3 up two questions but MRR flat: not a clean win


def test_compare_and_recommend():
    rows = compare([R("vector", .5, .7, .8, .60, 30), R("hybrid", .55, .75, .85, .62, 45),
                    R("vector+rerank", .7, .85, .9, .75, 400), R("hybrid+rerank", .6, .6, .7, .5, 450)])
    v = {r["config"]: r for r in rows}
    assert v["vector"]["verdict"] == "baseline" and v["hybrid"]["verdict"] == "no clear difference"
    assert v["vector+rerank"]["verdict"] == "better" and v["hybrid+rerank"]["verdict"] == "worse"
    assert abs(v["vector+rerank"]["latency_x"] - 400 / 30) < 1e-9
    assert recommend(rows) == "vector+rerank"
    assert recommend([r for r in rows if r["config"] in ("vector", "hybrid")]) == "vector"   # nothing clearly better -> keep baseline


def test_flips_and_summarize():
    base = [{"id": "q1", "answerable": True, "rank_section": 5}, {"id": "q2", "answerable": True, "rank_section": 1},
            {"id": "q3", "answerable": False, "rank_section": None}]
    other = [{"id": "q1", "answerable": True, "rank_section": 2}, {"id": "q2", "answerable": True, "rank_section": 4},
             {"id": "q3", "answerable": False, "rank_section": None}]
    assert flips(base, other, 3) == {"gained": ["q1"], "lost": ["q2"]}
    res = {"metrics": {"hit@1_section": .1, "hit@3_section": .2, "hit@5_section": .3, "mrr@10_section": .4, "hit@5_doc": .5, "mrr@10_doc": .6},
           "latency": {"mean_ms": 10, "p95_ms": 20}}
    assert summarize("x", res)["mrr@10"] == .4
