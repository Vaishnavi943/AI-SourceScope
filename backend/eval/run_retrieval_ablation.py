"""Do hybrid search and the reranker actually help?   Run from backend/:

  python eval/run_retrieval_ablation.py [--strategies A,B]

Runs the SAME frozen questions through four configurations per chunking strategy:
  vector | hybrid | vector+rerank | hybrid+rerank
and reports Hit@k, MRR, latency and a plain verdict versus the vector baseline. Keep a change only if it helps.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.ablation import compare, flips, recommend, summarize  # noqa: E402
from eval.run_retrieval_eval import LOCK, RESULTS, load_questions, q_hash, run_strategy  # noqa: E402

CONFIGS = [("vector", "vector", False), ("hybrid", "hybrid", False),
           ("vector+rerank", "vector", True), ("hybrid+rerank", "hybrid", True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", default="A,B")
    args = ap.parse_args()
    if LOCK.exists() and LOCK.read_text().strip() != q_hash():
        sys.exit("questions.json changed after --freeze.")
    if not LOCK.exists():
        print("WARNING: questions are not frozen.")
    from app.config import settings
    qs = load_questions()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {"timestamp": ts, "embedding_id": settings.embedding_id, "questions_sha256": q_hash(),
           "reranker_model": settings.reranker_model, "candidate_pool": settings.candidate_pool, "rrf_k": settings.rrf_k,
           "n_answerable": sum(q["answerable"] for q in qs), "strategies": {}}
    csv_rows = []
    for strat in [s.strip().upper() for s in args.strategies.split(",")]:
        results = {}
        for name, retrieval, rerank in CONFIGS:
            print(f"[{strat}] {name} ...")
            results[name] = run_strategy(strat, qs, retrieval, rerank, warmup=True)
        rows = compare([summarize(n, r) for n, r in results.items()])
        fl = {n: flips(results["vector"]["per_question"], results[n]["per_question"]) for n in results if n != "vector"}
        rec = recommend(rows)
        out["strategies"][strat] = {
            "rows": rows, "flips": fl, "recommended": rec,
            "per_question": {n: [{"id": r["id"], "rank_doc": r["rank_doc"], "rank_section": r["rank_section"], "top_score": r["top_score"]}
                                 for r in res["per_question"]] for n, res in results.items()}}
        csv_rows += [{"strategy": strat, **{k: v for k, v in r.items()}} for r in rows]

        print(f"\nSTRATEGY {strat}   (section-level, {out['n_answerable']} answerable questions)")
        print(f"{'config':<15}{'Hit@1':>7}{'Hit@3':>7}{'Hit@5':>7}{'MRR@10':>8}{'ms avg':>8}{'ms p95':>8}  verdict")
        print("-" * 78)
        for r in rows:
            x = f"{r['latency_x']:.1f}x" if r["latency_x"] and r["config"] != "vector" else ""
            print(f"{r['config']:<15}{r['hit@1']:>7.2f}{r['hit@3']:>7.2f}{r['hit@5']:>7.2f}{r['mrr@10']:>8.3f}"
                  f"{r['mean_ms'] or 0:>8.0f}{r['p95_ms'] or 0:>8.0f}  {r['verdict']} {x}")
        for n, f in fl.items():
            if f["gained"] or f["lost"]:
                print(f"  {n}: top-3 gained {f['gained'] or '-'}  lost {f['lost'] or '-'}")
        print(f"  -> recommended for {strat}: {rec}")

    (RESULTS / f"{ts}_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(RESULTS / f"{ts}_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print("\nHonest reading: with 20 answerable questions, one question = 0.05 Hit@k; the gain must beat that noise AND justify the latency.")
    print("If a config says 'no clear difference' or 'worse', leave RETRIEVAL_MODE=vector / RERANK=false and write that down.")
    print("To switch: set RETRIEVAL_MODE / RERANK in .env, then re-run run_answer_eval.py (it records the config).")
    print(f"Saved eval/results/{ts}_ablation.json")


if __name__ == "__main__":
    main()
