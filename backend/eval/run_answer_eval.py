"""Answer evaluation of three pipelines on the frozen 30 questions (+ a separate conversation set).

  A      Simple RAG, chunking A
  B      Simple RAG, chunking B
  AGENT  LangGraph agent, run with the better chunking (see --agent-chunking)

Run from backend/:
  python eval/run_answer_eval.py validate            # check gold docs/sections of the conversation set (and the 30)
  python eval/run_answer_eval.py run                 # all pipelines on both question sets (needs index + LLM key)
  python eval/run_answer_eval.py sheet               # CSVs to label by hand
  python eval/run_answer_eval.py judge               # OPTIONAL LLM-judge pass (never final)
  python eval/run_answer_eval.py analyze [--price-in 3 --price-out 15]   # metrics -> results JSON + docs/RESULTS.md
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.answer_metrics import answer_sha, build_record, compare_agent, compute_metrics, read_labels, resolve  # noqa: E402
from eval.metrics import as_list, norm  # noqa: E402
from eval.report import render_results_md  # noqa: E402
from eval.run_retrieval_eval import LOCK, load_questions, q_hash  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
RESULTS, LABELS_DIR = EVAL_DIR / "results", EVAL_DIR / "labels"
DOCS_DIR = EVAL_DIR.parents[1] / "docs"
CONV_FILE = EVAL_DIR / "conversation_set.json"

# set name -> (answers-file kind, labels file, sheet suffix)
SETS = {"main": ("answers", "labels.csv", "label_sheet"), "conv": ("conv", "conv_labels.csv", "conv_label_sheet")}


def load_conversation() -> list[dict]:
    return json.loads(CONV_FILE.read_text(encoding="utf-8"))["items"]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_set(name: str) -> list[dict]:
    return load_questions() if name == "main" else load_conversation()


def pipeline_names(data: dict) -> dict[str, str]:
    names = {}
    for key, d in data.items():
        names[key] = f"Agentic-{d.get('chunking', '?')}" if key == "AGENT" else f"Simple-{key}"
    return dict(sorted(names.items(), key=lambda kv: ("A", "B", "AGENT").index(kv[0]) if kv[0] in ("A", "B", "AGENT") else 9))


# ---------------- helpers ----------------
def latest_answers(ts: str | None = None, kind: str = "answers", required: bool = True) -> tuple[str | None, dict]:
    files = sorted(RESULTS.glob(f"*_{kind}_*.json"))
    if ts:
        files = [f for f in files if f.name.startswith(ts)]
    if not files:
        if required:
            sys.exit("No answers file found. Run:  python eval/run_answer_eval.py run")
        return None, {}
    ts = files[-1].name.split(f"_{kind}_")[0]
    data = {}
    for f in sorted(RESULTS.glob(f"{ts}_{kind}_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        data[d["strategy"]] = d
    return ts, data


def save_answers(ts: str, kind: str, d: dict) -> None:
    (RESULTS / f"{ts}_{kind}_{d['strategy']}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def choose_agent_chunking(arg: str) -> tuple[str, str]:
    """'auto' picks the chunking with the better section-level MRR@10 in the latest retrieval run (decided BEFORE answers exist)."""
    if arg in ("A", "B"):
        return arg, "chosen on the command line"
    mrr = {}
    for s in ("A", "B"):
        files = sorted(RESULTS.glob(f"*_retrieval_{s}.json"))
        if files:
            mrr[s] = json.loads(files[-1].read_text(encoding="utf-8"))["metrics"]["mrr@10_section"]
    if len(mrr) < 2:
        return "A", "no retrieval results for both strategies; defaulted to A (run eval/run_retrieval_eval.py first)"
    best = "B" if mrr["B"] > mrr["A"] else "A"
    return best, f"better section-level MRR@10 in the retrieval eval (A {mrr['A']:.3f} vs B {mrr['B']:.3f}); ties go to A"


# ---------------- validate ----------------
def validate_items(items: list[dict], name: str) -> list[str]:
    from app.config import settings
    from app.ingest.loader import load_sources
    doc_ids, problems = {s["doc_id"] for s in load_sources()}, []
    for q in items:
        for key in ("id", "question", "answerable", "gold_doc_id", "gold_section", "reference_answer"):
            if q.get(key) in (None, "", []):
                problems.append(f"{name}/{q.get('id', '?')}: missing '{key}'")
        for d in as_list(q.get("gold_doc_id")):
            if d not in doc_ids:
                problems.append(f"{name}/{q['id']}: unknown gold_doc_id '{d}'")
                continue
            meta = settings.raw_dir / f"{d}.json"
            if meta.exists():
                heads = [norm(h["text"]) for h in json.loads(meta.read_text(encoding="utf-8"))["headings"]]
                if not any(norm(g) and norm(g) in h for g in as_list(q.get("gold_section")) for h in heads):
                    problems.append(f"{name}/{q['id']}: none of {as_list(q.get('gold_section'))} found among headings of '{d}' (it may belong to another gold doc)")
        if q.get("history") is not None and not (isinstance(q["history"], list) and all("role" in m and "content" in m for m in q["history"])):
            problems.append(f"{name}/{q['id']}: history must be a list of {{role, content}}")
    return problems


def cmd_validate(a):
    problems = validate_items(load_conversation(), "conv")
    print(f"{len(load_conversation())} conversation items")
    print("\n".join(problems) if problems else "OK: all gold docs/sections found")
    print("(For the frozen 30 questions use: python eval/run_retrieval_eval.py --validate)")
    sys.exit(1 if problems else 0)


# ---------------- run ----------------
def cmd_run(a):
    if LOCK.exists() and LOCK.read_text().strip() != q_hash():
        sys.exit("questions.json changed after --freeze. Restore it before running.")
    if not LOCK.exists():
        print("WARNING: questions are not frozen (python eval/run_retrieval_eval.py --freeze).")
    from app.config import settings
    from app.rag.generator import LLMConfigError
    from app.rag.graph.run import run_agent
    from app.rag.pipeline import ask_sync
    k = a.k or settings.top_k
    retrieval = a.retrieval or settings.retrieval_mode
    rerank = settings.rerank if a.rerank is None else a.rerank
    chunking, why = choose_agent_chunking(a.agent_chunking)
    pipes = [s.strip().upper() for s in a.strategies.split(",")]
    sets = [s.strip() for s in a.sets.split(",")]
    model = f"{settings.llm_provider}:{settings.llm_model}"
    print(f"retrieval: {retrieval}{' + rerank' if rerank else ''} | agent chunking: {chunking} ({why})")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS.mkdir(parents=True, exist_ok=True)

    for set_name in sets:
        kind = SETS[set_name][0]
        items = load_set(set_name)
        for pipe in pipes:
            records = []
            for i, q in enumerate(items, 1):
                final, err = None, None
                for attempt in range(3):
                    try:
                        if pipe == "AGENT":   # non-interactive: an ambiguous question is searched, never paused
                            final = run_agent(q["question"], chunking, messages=q.get("history"), k=k, retrieval=retrieval, rerank=rerank, include_retrieved=True)
                        else:                 # simple pipelines have no memory: a follow-up arrives as typed
                            final = ask_sync(q["question"], pipe, k, retrieval=retrieval, rerank=rerank)
                        err = None
                        break
                    except LLMConfigError as e:
                        sys.exit(f"LLM not configured: {e}")
                    except Exception as e:  # transient API error: retry, then record it
                        err = f"{e.__class__.__name__}: {e}"
                        time.sleep(2 * (attempt + 1))
                rec = build_record(q, final, err)
                records.append(rec)
                state = "ERROR" if err else ("abstained" if rec["abstained"] else "answered")
                extra = f" retries={rec['retries']}" if pipe == "AGENT" and not err else ""
                print(f"[{set_name}/{pipe}] {i:>2}/{len(items)} {q['id']} {state:<9}{extra}")
            save_answers(ts, kind, {
                "strategy": pipe, "set": set_name, "mode": "agentic" if pipe == "AGENT" else "simple",
                "chunking": chunking if pipe == "AGENT" else pipe, "chunking_reason": why if pipe == "AGENT" else None,
                "timestamp": ts, "k": k, "threshold": settings.abstain_threshold, "model": model, "embedding_id": settings.embedding_id,
                "retrieval": retrieval, "rerank": rerank, "questions_sha256": q_hash() if set_name == "main" else file_sha(CONV_FILE),
                "n_questions": len(items), "records": records})
    print(f"\nSaved eval/results/{ts}_*.json  ->  next: python eval/run_answer_eval.py sheet")


# ---------------- label sheets ----------------
SHEET_COLS = ["strategy", "id", "type", "answerable", "question", "history", "reference_answer", "model_answer", "abstained", "cited",
              "gold_doc", "gold_section", "gold_in_topk", "agent_notes", "cited_passages_text", "answer_sha",
              "label", "citation_supported", "notes", "llm_label", "llm_citation_supported", "llm_reason"]


def history_text(h) -> str:
    return " / ".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in h or [])


def agent_notes(r: dict) -> str:
    if "retries" not in r:
        return ""
    return (f"route={r['route']}; rewrites={r['retries']}; regenerations={r['regenerations']}; grounded={r['grounded']}; "
            f"kept={len(r['passages'])}; dropped={len(r.get('dropped', []))}; searched as: {r.get('search_query')}")


def cmd_sheet(a):
    for set_name in [s.strip() for s in a.sets.split(",")]:
        kind, _, suffix = SETS[set_name]
        ts, data = latest_answers(a.ts, kind, required=set_name == "main")
        if not data:
            continue
        path = LABELS_DIR / f"{ts}_{suffix}.csv"
        LABELS_DIR.mkdir(exist_ok=True)
        todo = 0
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_COLS)
            w.writeheader()
            for strat, d in data.items():
                for r in d["records"]:
                    by_n = {p["rank"]: p for p in r["passages"]}
                    cited_txt = "\n\n".join(f"[{c['n']}] ({by_n[c['n']]['title']}) {by_n[c['n']]['text']}" for c in r["citations"] if c["n"] in by_n)
                    j = r.get("llm_judge") or {}
                    needs = not r["abstained"] and not r.get("error")
                    todo += needs
                    w.writerow({
                        "strategy": strat, "id": r["id"], "type": r["type"], "answerable": r["answerable"], "question": r["question"],
                        "history": history_text(r.get("history")), "reference_answer": r["reference_answer"] or "(unanswerable: should abstain)",
                        "model_answer": r["answer"], "abstained": r["abstained"], "cited": ",".join(str(c["n"]) for c in r["citations"]),
                        "gold_doc": json.dumps(r["gold_doc_id"]) if r["gold_doc_id"] else "", "gold_section": json.dumps(r["gold_section"]) if r["gold_section"] else "",
                        "gold_in_topk": r["gold_in_topk_section"], "agent_notes": agent_notes(r), "cited_passages_text": cited_txt, "answer_sha": r["answer_sha"],
                        "label": "abstained" if r["abstained"] else "", "citation_supported": "",
                        "llm_label": j.get("label", ""), "llm_citation_supported": j.get("citation_supported", ""), "llm_reason": j.get("reason", "")})
        print(f"Wrote {path}: {todo} answers need a label. Save the filled file as eval/labels/{SETS[set_name][1]}")
    print("Guide: eval/labels/LABELING_GUIDE.md   then:  python eval/run_answer_eval.py analyze")


# ---------------- optional LLM judge ----------------
JUDGE_SYSTEM = """You grade answers from a documentation Q&A system. Be strict.
Labels: correct (fully answers, matches the reference, nothing unsupported), partial (incomplete or a minor unsupported extra),
wrong (contradicts the reference/passages or answers a different question), hallucinated (states specifics found in no passage,
or answers a question the documents do not cover).
citation_supported: yes (every cited passage supports its claim), no (at least one does not), na (nothing to cite).
Return ONLY JSON: {"label": "...", "citation_supported": "...", "reason": "<one short sentence>"}"""


def parse_judge(text: str) -> dict | None:
    try:
        d = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def cmd_judge(a):
    from app.config import settings
    from app.rag.generator import stream_completion
    if a.judge_model:
        settings.llm_model = a.judge_model
    n = 0
    for set_name in [s.strip() for s in a.sets.split(",")]:
        kind = SETS[set_name][0]
        ts, data = latest_answers(a.ts, kind, required=set_name == "main")
        for d in data.values():
            for r in d["records"]:
                if r["abstained"] or r.get("error") or (r.get("llm_judge") and not a.redo):
                    continue
                passages = "\n\n".join(f"[{p['rank']}] {p['text']}" for p in r["passages"])
                ref = r["reference_answer"] or "(none: the documents do NOT cover this question, so any substantive answer is hallucinated)"
                earlier = f"Earlier conversation: {history_text(r.get('history'))}\n" if r.get("history") else ""
                user = (f"{earlier}Question: {r['question']}\nReference answer: {ref}\n\nModel answer: {r['answer']}\n"
                        f"Cited passage numbers: {[c['n'] for c in r['citations']]}\n\nPassages the answer was written from:\n{passages}")
                text = "".join(ev["text"] for ev in stream_completion(JUDGE_SYSTEM, user) if ev["type"] == "token")
                j = parse_judge(text)
                r["llm_judge"] = {**(j or {"label": None, "citation_supported": None, "reason": f"unparseable: {text[:80]}"}),
                                  "model": settings.llm_model, "judged_by": "LLM (not final)"}
                n += 1
                print(f"[{set_name}/{d['strategy']}] {r['id']} -> {r['llm_judge'].get('label')}")
        for d in data.values():
            save_answers(ts, kind, d)
    print(f"Judged {n} answers. LLM labels are advisory: your manual labels are final. Re-run `sheet` to see them next to each answer.")


# ---------------- analyze ----------------
def load_retrieval() -> dict:
    out = {}
    for s in ("A", "B"):
        files = sorted(RESULTS.glob(f"*_retrieval_{s}.json"))
        if files:
            d = json.loads(files[-1].read_text(encoding="utf-8"))
            out[s] = {k: d[k] for k in ("timestamp", "questions_sha256", "metrics", "metrics_by_type", "histogram", "score_stats", "threshold_suggestion")}
    return out


# extra fields only the agentic pipeline records
ROW_KEYS = ("route", "route_reason", "search_query", "sub_queries", "retries", "regenerations", "grounded", "grounding_verified",
            "unsupported_sentences", "low_confidence", "trace", "dropped", "attempts")


def analyze_set(set_name: str, ts: str | None, a, stale_out: list[str]):
    kind, labels_file, _ = SETS[set_name]
    ts, data = latest_answers(ts, kind, required=set_name == "main")
    if not data:
        return None
    answers = {s: d["records"] for s, d in data.items()}
    first = next(iter(data.values()))
    labels_path = LABELS_DIR / labels_file
    manual, stale = {s: {} for s in answers}, []
    if labels_path.exists():
        manual, problems, stale = read_labels(labels_path, answers)
        for p in problems:
            print(f"LABEL PROBLEM ({set_name}):", p)
    elif not a.fill_with_llm:
        print(f"No eval/labels/{labels_file} yet: answer-quality metrics for the {set_name} set will be incomplete (abstention metrics are automatic).")
    if stale:
        print(f"WARNING ({set_name}): {len(stale)} labels ignored because the answer changed since labeling: {', '.join(stale)}")
    stale_out += [f"{set_name}:{x}" for x in stale]

    prices = (a.price_in, a.price_out) if a.price_in is not None and a.price_out is not None else None
    out = {"answers_ts": ts, "meta": first, "strategies": {}, "per_question": {}, "label_status": {}, "sources": {}, "provisional": False}
    for s, recs in answers.items():
        finals = {r["id"]: resolve(r, manual.get(s, {}).get(r["id"]), r.get("llm_judge"), a.fill_with_llm) for r in recs}
        m = compute_metrics(recs, finals, a.gold_level, prices)
        out["strategies"][s] = {k: v for k, v in m.items() if k != "failure_tags"}
        out["label_status"][s] = {"complete": m["labels_complete"], "missing": m["missing_labels"], "stale": [x for x in stale if x.startswith(s + "/")]}
        for fin in finals.values():
            if fin["label_source"]:
                out["sources"][fin["label_source"]] = out["sources"].get(fin["label_source"], 0) + 1
        out["provisional"] |= any(f["label_source"] == "llm" for f in finals.values())
        rows = []
        for r in recs:
            row = {"id": r["id"], "type": r["type"], "question": r["question"], "answerable": r["answerable"], "reference_answer": r["reference_answer"],
                   "gold_doc_id": r["gold_doc_id"], "gold_section": r["gold_section"], "answer": r["answer"], "abstained": r["abstained"],
                   "abstain_reason": r["abstain_reason"], "label": finals[r["id"]]["label"], "label_source": finals[r["id"]]["label_source"],
                   "citation_supported": finals[r["id"]]["citation_supported"], "top_score": r["top_score"],
                   "gold_in_topk": r[f"gold_in_topk_{a.gold_level}"], "failure": m["failure_tags"][r["id"]], "citations": r["citations"],
                   "invalid_citations": r["invalid_citations"], "passages": r["passages"], "error": r.get("error"),
                   "total_ms": r["timings"].get("total_ms"), "n_llm_calls": r.get("n_llm_calls", 0), "history": r.get("history")}
            for key in ROW_KEYS:
                if key in r:
                    row[key] = r[key]
            if "gold_in_retrieved_section" in r:
                row["gold_in_retrieved"] = r[f"gold_in_retrieved_{a.gold_level}"]
            rows.append(row)
        out["per_question"][s] = rows
    out["names"] = pipeline_names(data)
    if "AGENT" in out["strategies"]:
        base = data["AGENT"].get("chunking")
        if base in out["strategies"]:
            out["agent_vs_simple"] = {"baseline": base, **compare_agent(out["strategies"]["AGENT"], out["strategies"][base])}
    return out


def cmd_analyze(a):
    stale: list[str] = []
    main = analyze_set("main", a.ts, a, stale)
    conv = analyze_set("conv", a.ts, a, stale) if latest_answers(a.ts, "conv", required=False)[1] else None
    first = main["meta"]
    agent_info = next((json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob(f"{main['answers_ts']}_answers_AGENT.json")), None)
    summary = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "answers_ts": main["answers_ts"],
        "settings": {"k": first["k"], "threshold": first["threshold"], "model": first["model"], "embedding_id": first["embedding_id"],
                     "questions_sha256": first["questions_sha256"], "n_questions": first["n_questions"], "gold_level": a.gold_level,
                     "retrieval": first.get("retrieval", "vector"), "rerank": first.get("rerank", False),
                     "agent_chunking": agent_info["chunking"] if agent_info else None, "agent_chunking_reason": agent_info.get("chunking_reason") if agent_info else None,
                     "prices_per_mtok": {"input": a.price_in, "output": a.price_out} if a.price_in is not None and a.price_out is not None else None},
        "provisional": main["provisional"] or bool(conv and conv["provisional"]),
        "label_status": main["label_status"], "label_sources": main["sources"], "pipeline_names": main["names"],
        "strategies": main["strategies"], "per_question": main["per_question"], "agent_vs_simple": main.get("agent_vs_simple"),
        "retrieval": load_retrieval(),
    }
    if conv:
        summary["conversation"] = {"answers_ts": conv["answers_ts"], "n_items": conv["meta"]["n_questions"], "sha256": conv["meta"]["questions_sha256"],
                                   "label_status": conv["label_status"], "label_sources": conv["sources"], "pipeline_names": conv["names"],
                                   "strategies": conv["strategies"], "per_question": conv["per_question"], "agent_vs_simple": conv.get("agent_vs_simple")}
    for s, rr in summary["retrieval"].items():
        if rr["questions_sha256"] != first["questions_sha256"]:
            print(f"WARNING: retrieval results for {s} used a different questions.json than the answers.")

    out = RESULTS / f"{summary['timestamp']}_eval_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    DOCS_DIR.mkdir(exist_ok=True)
    (DOCS_DIR / "RESULTS.md").write_text(render_results_md(summary), encoding="utf-8")

    names = summary["pipeline_names"]
    print(f"\n{'metric':<30}" + "".join(f"{names[s]:>13}" for s in names))
    for label, key in [("accuracy (strict)", "accuracy_strict"), ("accuracy (lenient)", "accuracy_lenient"), ("citation correct", "citation_correct_rate"),
                       ("correct abstention", "correct_abstention_rate"), ("false abstention", "false_abstention_rate"), ("hallucination share", "hallucination_rate")]:
        print(f"{label:<30}" + "".join(f"{'n/a' if summary['strategies'][s][key] is None else format(summary['strategies'][s][key], '.0%'):>13}" for s in names))
    print(f"{'mean latency (ms)':<30}" + "".join(f"{(summary['strategies'][s]['latency']['mean_total_ms'] or 0):>13.0f}" for s in names))
    print(f"{'mean LLM calls / question':<30}" + "".join(f"{summary['strategies'][s]['per_question_cost']['mean_llm_calls']:>13.1f}" for s in names))
    for s in names:
        st = summary["label_status"][s]
        if not st["complete"]:
            print(f"[{names[s]}] labels incomplete; missing: {', '.join(st['missing']) or '-'}")
    avs = summary.get("agent_vs_simple")
    if avs:
        print(f"\nAgent vs {names[avs['baseline']]}: good outcomes {avs['good_outcomes_agent']} vs {avs['good_outcomes_base']} of 30 -> {avs['verdict']}"
              f" | latency x{avs['latency_x'] or 0:.1f}, tokens x{avs['tokens_x'] or 0:.1f}")
    if summary["provisional"]:
        print("\nPROVISIONAL: LLM-judged labels were used. Finish manual labeling before publishing.")
    print(f"\nSaved {out.name} (in eval/results/) and docs/RESULTS.md")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    r = sub.add_parser("run")
    r.add_argument("--strategies", default="A,B,AGENT", help="pipelines to run: A, B, AGENT")
    r.add_argument("--sets", default="main,conv")
    r.add_argument("--agent-chunking", default="auto", choices=["auto", "A", "B"])
    r.add_argument("--k", type=int)
    r.add_argument("--retrieval", choices=["vector", "hybrid"])
    r.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    s = sub.add_parser("sheet"); s.add_argument("--ts"); s.add_argument("--sets", default="main,conv")
    j = sub.add_parser("judge"); j.add_argument("--ts"); j.add_argument("--redo", action="store_true"); j.add_argument("--judge-model"); j.add_argument("--sets", default="main,conv")
    n = sub.add_parser("analyze"); n.add_argument("--ts"); n.add_argument("--fill-with-llm", action="store_true")
    n.add_argument("--gold-level", choices=["section", "doc"], default="section")
    n.add_argument("--price-in", type=float, help="USD per 1M input tokens (enables cost figures)")
    n.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    a = ap.parse_args()
    {"validate": cmd_validate, "run": cmd_run, "sheet": cmd_sheet, "judge": cmd_judge, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
