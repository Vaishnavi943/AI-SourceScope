"""Retrieval evaluation.   Run from backend/:

  python eval/run_retrieval_eval.py --validate     # check questions.json against cached docs (no embeddings)
  python eval/run_retrieval_eval.py --freeze       # lock questions.json (stores its hash)
  python eval/run_retrieval_eval.py                # run A and B, print tables, save JSON + CSV
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import (as_list, doc_hit, first_rank, histogram, norm, retrieval_metrics,  # noqa: E402
                          section_hit, suggest_thresholds, threshold_sweep)

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.json"
LOCK = EVAL_DIR / "questions.sha256"
RESULTS = EVAL_DIR / "results"
DEPTH = 10  # retrieve 10 per question: Hit@1/3/5 are read off the top, MRR uses all 10


def latency_stats(ms: list) -> dict:
    xs = sorted(x for x in ms if x is not None)
    if not xs:
        return {"mean_ms": None, "p95_ms": None}
    return {"mean_ms": round(sum(xs) / len(xs), 1), "p95_ms": xs[int(0.95 * (len(xs) - 1))]}


def q_hash() -> str:
    return hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]


def validate() -> int:
    """Catch typos before they silently turn into 'misses'. Needs only the cached docs."""
    from app.config import settings
    from app.ingest.loader import load_sources
    qs, problems = load_questions(), []
    doc_ids = {s["doc_id"] for s in load_sources()}
    for q in qs:
        for key in ("id", "question", "answerable"):
            if key not in q:
                problems.append(f"{q.get('id', '?')}: missing '{key}'")
        if not q.get("answerable"):
            continue
        golds = as_list(q.get("gold_doc_id"))
        if not golds or not as_list(q.get("gold_section")) or not q.get("reference_answer"):
            problems.append(f"{q['id']}: answerable question needs gold_doc_id, gold_section, reference_answer")
        for d in golds:
            if d not in doc_ids:
                problems.append(f"{q['id']}: unknown gold_doc_id '{d}'")
                continue
            meta_path = settings.raw_dir / f"{d}.json"
            if meta_path.exists():
                heads = [norm(h["text"]) for h in json.loads(meta_path.read_text(encoding="utf-8"))["headings"]]
                found = [g for g in as_list(q["gold_section"]) if any(norm(g) and norm(g) in h for h in heads)]
                if not found:
                    problems.append(f"{q['id']}: none of {as_list(q['gold_section'])} found among headings of '{d}'")
    n_ans = sum(bool(q.get("answerable")) for q in qs)
    print(f"{len(qs)} questions ({n_ans} answerable, {len(qs) - n_ans} unanswerable)")
    print("\n".join(problems) if problems else "OK: all gold docs/sections found")
    return 1 if problems else 0


def run_strategy(strategy: str, qs: list[dict], retrieval: str = "vector", rerank: bool = False, warmup: bool = False) -> dict:
    from app.rag.retriever import search
    records = []
    if warmup:  # load models / indexes first so one-off start-up cost is not counted as latency
        search(qs[0]["question"], strategy, DEPTH, retrieval=retrieval, rerank=rerank)
    for q in qs:
        out = search(q["question"], strategy, DEPTH, retrieval=retrieval, rerank=rerank)
        res = out["results"]
        rec = {"id": q["id"], "type": q.get("type", ""), "answerable": q["answerable"],
               "question": q["question"], "top_score": out.get("top_score", res[0]["score"] if res else 0.0), "retrieval_ms": out["timings"].get("total_ms"),
               "top_doc_id": res[0]["doc_id"] if res else "", "top_section": res[0]["section_heading"] if res else "",
               "rank_doc": None, "rank_section": None,
               "retrieved": [{"rank": r["rank"], "chunk_id": r["chunk_id"], "score": r["score"],
                              "doc_id": r["doc_id"], "section": r["section_heading"]} for r in res]}
        if q["answerable"]:
            rec["rank_doc"] = first_rank(res, lambda r: doc_hit(r, q["gold_doc_id"]))
            rec["rank_section"] = first_rank(res, lambda r: section_hit(r, q["gold_doc_id"], q["gold_section"]))
            rec["gold_doc_id"], rec["gold_section"] = q["gold_doc_id"], q["gold_section"]
        records.append(rec)

    ans = [r for r in records if r["answerable"]]
    unans = [r for r in records if not r["answerable"]]
    a_scores, u_scores = [r["top_score"] for r in ans], [r["top_score"] for r in unans]
    sweep = threshold_sweep(a_scores, u_scores)
    by_type = {t: retrieval_metrics([r for r in ans if r["type"] == t])
               for t in sorted({r["type"] for r in ans})}
    return {
        "strategy": strategy, "depth": DEPTH, "config": {"retrieval": retrieval, "rerank": rerank},
        "latency": latency_stats([r["retrieval_ms"] for r in records]),
        "metrics": retrieval_metrics(ans), "metrics_by_type": by_type,
        "score_stats": {"answerable": {"min": min(a_scores), "max": max(a_scores), "mean": sum(a_scores) / len(a_scores)},
                        "unanswerable": {"min": min(u_scores), "max": max(u_scores), "mean": sum(u_scores) / len(u_scores)}},
        "histogram": {"bin_width": 0.05, "answerable": histogram(a_scores), "unanswerable": histogram(u_scores)},
        "threshold_sweep": sweep, "threshold_suggestion": suggest_thresholds(sweep),
        "per_question": records,
    }


def print_report(results: dict[str, dict]) -> None:
    keys = ["hit@1", "hit@3", "hit@5"]
    print("\nRETRIEVAL (answerable questions only)")
    print(f"{'metric':<22}" + "".join(f"{'Strategy ' + s:>14}" for s in results))
    print("-" * (22 + 14 * len(results)))
    for level in ("doc", "section"):
        for k in keys:
            print(f"{k + ' (' + level + ')':<22}" + "".join(f"{r['metrics'][f'{k}_{level}']:>14.2f}" for r in results.values()))
        print(f"{'MRR@10 (' + level + ')':<22}" + "".join(f"{r['metrics'][f'mrr@10_{level}']:>14.2f}" for r in results.values()))
    print("\nSection-level Hit@3 by question type")
    types = sorted({t for r in results.values() for t in r["metrics_by_type"]})
    for t in types:
        row = "".join(f"{results[s]['metrics_by_type'][t]['hit@3_section']:>14.2f}" for s in results)
        n = next(r["metrics_by_type"][t]["n_answerable"] for r in results.values())
        print(f"{t + f' (n={n})':<22}{row}")

    for s, r in results.items():
        st, h = r["score_stats"], r["histogram"]
        print(f"\nSTRATEGY {s}: top-1 score distribution (bins of 0.05)")
        print(f"  answerable   mean {st['answerable']['mean']:.2f} (min {st['answerable']['min']:.2f}, max {st['answerable']['max']:.2f})")
        print(f"  unanswerable mean {st['unanswerable']['mean']:.2f} (min {st['unanswerable']['min']:.2f}, max {st['unanswerable']['max']:.2f})")
        print(f"  {'bin':<10}{'answerable':<22}unanswerable")
        for i, (a, u) in enumerate(zip(h["answerable"], h["unanswerable"])):
            if a or u:
                print(f"  {i * 0.05:.2f}-{(i + 1) * 0.05:.2f}  {'#' * a:<22}{'#' * u}")
        sg = r["threshold_suggestion"]
        b, c = sg["balanced"], sg["constrained"]
        print(f"  suggested threshold (balanced)      {b['threshold']:.2f}: correct-abstain {b['correct_abstain']:.0%}, false-abstain {b['false_abstain']:.0%}")
        if c:
            print(f"  suggested threshold (false<=10%)    {c['threshold']:.2f}: correct-abstain {c['correct_abstain']:.0%}, false-abstain {c['false_abstain']:.0%}")
    print("\nCaution: with only 30 questions, a threshold tuned on them is in-sample. Pick a value with some margin,")
    print("and treat the abstention numbers you report later as optimistic.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--strategies", default="A,B")
    args = ap.parse_args()

    if args.validate:
        sys.exit(validate())
    if args.freeze:
        LOCK.write_text(q_hash() + "\n")
        print(f"Frozen. questions.json sha256 = {q_hash()[:16]}...  (stored in eval/questions.sha256)")
        return
    if LOCK.exists() and LOCK.read_text().strip() != q_hash():
        sys.exit("questions.json changed after --freeze. Restore it, or delete eval/questions.sha256 knowing your results are no longer comparable.")
    if not LOCK.exists():
        print("WARNING: questions are not frozen yet (run --validate, fix, then --freeze before tuning).")

    from app.config import settings
    qs = load_questions()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {}
    for s in [x.strip().upper() for x in args.strategies.split(",")]:
        print(f"running strategy {s} ...")
        results[s] = run_strategy(s, qs)
        meta = {"timestamp": ts, "embedding_id": settings.embedding_id, "questions_sha256": q_hash(),
                "n_questions": len(qs)}
        (RESULTS / f"{ts}_retrieval_{s}.json").write_text(
            json.dumps({**meta, **results[s]}, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["strategy", "id", "type", "answerable", "top_score", "top_doc_id", "top_section", "rank_doc", "rank_section"]
    with open(RESULTS / f"{ts}_retrieval_questions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for s, r in results.items():
            for rec in r["per_question"]:
                w.writerow({"strategy": s, **rec})
    print_report(results)
    print(f"\nSaved to eval/results/{ts}_retrieval_*.json and {ts}_retrieval_questions.csv")


if __name__ == "__main__":
    main()
