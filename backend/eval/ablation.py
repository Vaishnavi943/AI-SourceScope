"""Compare retrieval configurations against the plain-vector baseline (pure functions, unit-tested).

Verdict rule (section-level metrics, 20 answerable questions):
  better  : MRR@10 up by >= 0.05 AND Hit@3 not down
  worse   : MRR@10 down by >= 0.05 AND Hit@3 not up
  no clear difference : |MRR change| < 0.05 AND |Hit@3 change| < 0.10 (i.e. fewer than 2 questions)
  mixed   : anything else
One question is worth 0.05 of Hit@k with 20 questions, so small moves are noise.
"""
MRR_STEP, HIT_STEP = 0.05, 0.10


def summarize(name: str, result: dict) -> dict:
    m, lat = result["metrics"], result["latency"]
    return {"config": name, "hit@1": m["hit@1_section"], "hit@3": m["hit@3_section"], "hit@5": m["hit@5_section"],
            "mrr@10": m["mrr@10_section"], "hit@5_doc": m["hit@5_doc"], "mrr@10_doc": m["mrr@10_doc"],
            "mean_ms": lat["mean_ms"], "p95_ms": lat["p95_ms"]}


def verdict(d_mrr: float, d_hit3: float) -> str:
    if d_mrr >= MRR_STEP - 1e-9 and d_hit3 >= -1e-9:
        return "better"
    if d_mrr <= -MRR_STEP + 1e-9 and d_hit3 <= 1e-9:
        return "worse"
    if abs(d_mrr) < MRR_STEP - 1e-9 and abs(d_hit3) < HIT_STEP - 1e-9:
        return "no clear difference"
    return "mixed"


def compare(rows: list[dict], baseline: str = "vector") -> list[dict]:
    base = next(r for r in rows if r["config"] == baseline)
    out = []
    for r in rows:
        d_mrr, d_hit3 = r["mrr@10"] - base["mrr@10"], r["hit@3"] - base["hit@3"]
        ratio = (r["mean_ms"] / base["mean_ms"]) if r["mean_ms"] and base["mean_ms"] else None
        out.append({**r, "d_mrr": round(d_mrr, 4), "d_hit3": round(d_hit3, 4), "latency_x": ratio,
                    "verdict": "baseline" if r["config"] == baseline else verdict(d_mrr, d_hit3)})
    return out


def flips(base_records: list[dict], other_records: list[dict], k: int = 3) -> dict:
    """Which answerable questions entered / left the top-k (section-level) versus the baseline."""
    def hit(r):
        return r["rank_section"] is not None and r["rank_section"] <= k
    base = {r["id"]: hit(r) for r in base_records if r["answerable"]}
    gained = [r["id"] for r in other_records if r["answerable"] and hit(r) and not base[r["id"]]]
    lost = [r["id"] for r in other_records if r["answerable"] and not hit(r) and base[r["id"]]]
    return {"gained": gained, "lost": lost}


def recommend(rows: list[dict]) -> str:
    better = [r for r in rows if r["verdict"] == "better"]
    if not better:
        return "vector"
    return sorted(better, key=lambda r: (-r["mrr@10"], r["mean_ms"] or 0))[0]["config"]
