"""Pure logic for answer evaluation (no model / network), so it can be unit-tested.

KEY DEFINITIONS
- Answerable question (20): accuracy_strict = correct / all answerable (abstaining counts as NOT correct)
                            accuracy_lenient = (correct + partial) / all answerable
- Citation correctness:     among answered answerable questions WITH citations, share labelled citation_supported=yes
- Unanswerable (10):        correct_abstention_rate = abstained / 10
- false_abstention_rate:    abstained / 20 answerable
- Failure tag for a wrong/partial/hallucinated answer:
      retrieval_failure  - the gold passage was NOT in the retrieved top-k
      generation_failure - the gold passage WAS retrieved but the answer is still bad
  Agentic pipeline only (a grader sits between retrieval and generation):
      grader_failure     - the gold passage was retrieved but the relevance grader dropped it
      "passages" for an agentic run = the kept passages the answer was written from, so "gold retrieved" there means
      "gold reached the model"; `dropped` holds what the grader removed.
"""
import csv
import hashlib
from collections import Counter

from eval.metrics import as_list, first_rank, doc_hit, section_hit

LABELS = ("correct", "partial", "wrong", "hallucinated")
CITE_VALUES = ("yes", "no", "na")
BAD = ("partial", "wrong", "hallucinated")


def answer_sha(answer: str) -> str:
    return hashlib.sha1((answer or "").encode("utf-8")).hexdigest()[:8]


def _flag_gold(passages: list[dict], q: dict) -> None:
    for p in passages:
        p["gold"] = section_hit(p, q["gold_doc_id"], q["gold_section"])


def build_record(q: dict, final: dict | None, error: str | None = None) -> dict:
    """One answers-file row from a question and a pipeline's final payload (simple or agentic)."""
    rec = {"id": q["id"], "type": q.get("type", ""), "question": q["question"], "answerable": q["answerable"],
           "reference_answer": q.get("reference_answer"), "gold_doc_id": q.get("gold_doc_id"),
           "gold_section": q.get("gold_section"), "error": error, "n_llm_calls": 0}
    if q.get("history"):
        rec["history"] = q["history"]
    if final is None:
        rec.update({"answer": "", "abstained": None, "abstain_reason": None, "citations": [], "invalid_citations": [],
                    "top_score": None, "passages": [], "rank_doc": None, "rank_section": None,
                    "gold_in_topk_doc": None, "gold_in_topk_section": None, "timings": {}, "usage": None,
                    "model": None, "answer_sha": answer_sha("")})
        return rec
    agentic = final.get("mode") == "agentic"
    passages = [dict(p) for p in final["passages"]]
    dropped = [dict(p) for p in final.get("dropped", [])]
    rank_doc = rank_sec = None
    gold_docs = as_list(q.get("gold_doc_id"))
    if q["answerable"]:
        _flag_gold(passages, q)
        _flag_gold(dropped, q)
        rank_doc = first_rank(passages, lambda p: doc_hit(p, q["gold_doc_id"]))
        rank_sec = first_rank(passages, lambda p: p.get("gold", False))
    rec.update({
        "answer": final["answer"], "abstained": final["abstained"], "abstain_reason": final["abstain_reason"],
        "citations": final["citations"], "invalid_citations": final["invalid_citations"],
        "top_score": final["top_score"], "passages": passages, "rank_doc": rank_doc, "rank_section": rank_sec,
        "gold_in_topk_doc": rank_doc is not None if q["answerable"] else None,
        "gold_in_topk_section": rank_sec is not None if q["answerable"] else None,
        # how many of the gold documents reached the model (matters for multi-part questions)
        "gold_docs_total": len(gold_docs), "gold_docs_covered": len(set(gold_docs) & {p["doc_id"] for p in passages}),
        "timings": final["timings"], "usage": final["usage"], "model": final.get("model"),
        "n_llm_calls": len(final["llm_calls"]) if agentic else (1 if final.get("model") else 0),
        "answer_sha": answer_sha(final["answer"]),
    })
    if agentic:
        retrieved = final.get("retrieved") or []
        attempts = []
        for n in sorted({d.get("attempt", 0) for d in retrieved}):
            ds = [d for d in retrieved if d.get("attempt", 0) == n]
            attempts.append({"attempt": n, "queries": sorted({d.get("query", "") for d in ds}), "n": len(ds),
                             "top_score": max(d["score"] for d in ds),
                             "gold_doc_hit": any(doc_hit(d, q["gold_doc_id"]) for d in ds) if q["answerable"] else None,
                             "gold_section_hit": any(section_hit(d, q["gold_doc_id"], q["gold_section"]) for d in ds) if q["answerable"] else None})
        rec.update({
            "dropped": dropped, "attempts": attempts,
            # gold seen by retrieval in the final round, whether or not the grader kept it
            "gold_in_retrieved_doc": (rank_doc is not None or any(doc_hit(p, q["gold_doc_id"]) for p in dropped)) if q["answerable"] else None,
            "gold_in_retrieved_section": (rank_sec is not None or any(p.get("gold") for p in dropped)) if q["answerable"] else None,
            **{k: final.get(k) for k in ("route", "route_reason", "search_query", "sub_queries", "retries", "regenerations", "grounded",
                                         "grounding_verified", "unsupported_sentences", "low_confidence", "trace", "llm_calls", "clarified_with")},
        })
    return rec


# ---------------- labels ----------------
def read_labels(path, answers: dict[str, list[dict]]) -> tuple[dict, list[str], list[str]]:
    """Return (labels[strategy][id] = {label, citation_supported}, problems, stale_keys)."""
    by_key = {(s, r["id"]): r for s, recs in answers.items() for r in recs}
    labels: dict[str, dict] = {s: {} for s in answers}
    problems, stale = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s, qid = row.get("strategy", "").strip().upper(), row.get("id", "").strip()
            rec = by_key.get((s, qid))
            if rec is None:
                problems.append(f"{s}/{qid}: no such answer in the answers file")
                continue
            if row.get("answer_sha", "").strip() != rec["answer_sha"]:
                stale.append(f"{s}/{qid}")
                continue
            label = row.get("label", "").strip().lower()
            cite = row.get("citation_supported", "").strip().lower()
            if label not in LABELS + ("abstained", ""):
                problems.append(f"{s}/{qid}: invalid label '{label}'")
                label = ""
            if cite not in CITE_VALUES + ("",):
                problems.append(f"{s}/{qid}: invalid citation_supported '{cite}'")
                cite = ""
            labels[s][qid] = {"label": label or None, "citation_supported": cite or None}
    return labels, problems, stale


def resolve(rec: dict, manual: dict | None, llm: dict | None, fill_llm: bool) -> dict:
    """Final label for one answer. Manual wins; LLM labels are used only if fill_llm is set."""
    if rec.get("error"):
        return {"label": None, "label_source": "error", "citation_supported": None, "cite_source": "error"}
    if rec["abstained"]:
        return {"label": "abstained", "label_source": "auto", "citation_supported": "none", "cite_source": "auto"}
    manual, llm = manual or {}, llm or {}
    label, lsrc = None, None
    if manual.get("label") in LABELS:
        label, lsrc = manual["label"], "manual"
    elif fill_llm and llm.get("label") in LABELS:
        label, lsrc = llm["label"], "llm"
    if not rec["citations"]:
        cite, csrc = "none", "auto"
    elif manual.get("citation_supported") in CITE_VALUES:
        cite, csrc = manual["citation_supported"], "manual"
    elif fill_llm and llm.get("citation_supported") in CITE_VALUES:
        cite, csrc = llm["citation_supported"], "llm"
    else:
        cite, csrc = None, None
    return {"label": label, "label_source": lsrc, "citation_supported": cite, "cite_source": csrc}


# ---------------- metrics ----------------
def failure_tag(rec: dict, fin: dict, gold_level: str = "section") -> str | None:
    if rec.get("error"):
        return "error"
    gold_in = rec.get(f"gold_in_topk_{gold_level}")
    retrieved = rec.get(f"gold_in_retrieved_{gold_level}", gold_in)      # simple pipelines: identical to gold_in
    if rec["answerable"] and rec["abstained"]:
        if gold_in:
            return "false_abstention:threshold" if rec["abstain_reason"] == "low_score" else "false_abstention:llm_declined"
        return "false_abstention:grader" if retrieved else "false_abstention:retrieval"
    if not rec["answerable"]:
        return None if rec["abstained"] else "answered_unanswerable"
    if fin["label"] in BAD:
        if gold_in:
            return "generation_failure"
        return "grader_failure" if retrieved else "retrieval_failure"
    if fin["label"] == "correct" and fin["citation_supported"] == "no":
        return "citation_mismatch"
    return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def compute_metrics(records: list[dict], finals: dict[str, dict], gold_level: str = "section", prices: tuple[float, float] | None = None) -> dict:
    ok = [r for r in records if not r.get("error")]
    ans = [r for r in ok if r["answerable"]]
    un = [r for r in ok if not r["answerable"]]
    n_ans = sum(1 for r in records if r["answerable"])
    n_un = len(records) - n_ans
    answered_ans = [r for r in ans if not r["abstained"]]
    answered_un = [r for r in un if not r["abstained"]]

    def missing(rs):
        return [r["id"] for r in rs if finals[r["id"]]["label"] is None or finals[r["id"]]["citation_supported"] is None]

    miss_ans, miss_un = missing(answered_ans), missing(answered_un)
    ans_complete = not miss_ans and len(ans) == n_ans
    counts = Counter(finals[r["id"]]["label"] for r in answered_ans)
    abst_ans = sum(1 for r in ans if r["abstained"])
    abst_un = sum(1 for r in un if r["abstained"])

    cited = [r for r in answered_ans if r["citations"]]
    cite_yes = sum(1 for r in cited if finals[r["id"]]["citation_supported"] == "yes")
    cite_no = sum(1 for r in cited if finals[r["id"]]["citation_supported"] == "no")
    all_answered = answered_ans + answered_un
    halluc = sum(1 for r in all_answered if finals[r["id"]]["label"] == "hallucinated")

    tags = {r["id"]: failure_tag(r, finals[r["id"]], gold_level) for r in records}
    tag_counts = Counter(t for t in tags.values() if t)
    cites_ok = ans_complete and cite_yes + cite_no == len(cited)
    return {
        "n_answerable": n_ans, "n_unanswerable": n_un, "n_errors": len(records) - len(ok),
        "labels_complete": ans_complete and not miss_un, "missing_labels": miss_ans + miss_un,
        "counts": {**{k: counts.get(k, 0) for k in LABELS}, "abstained": abst_ans, "answered": len(answered_ans)},
        "accuracy_strict": counts.get("correct", 0) / n_ans if ans_complete and n_ans else None,
        "accuracy_lenient": (counts.get("correct", 0) + counts.get("partial", 0)) / n_ans if ans_complete and n_ans else None,
        "accuracy_when_answered": counts.get("correct", 0) / len(answered_ans) if ans_complete and answered_ans else None,
        "false_abstention_rate": abst_ans / n_ans if n_ans else None, "false_abstentions": abst_ans,
        "correct_abstention_rate": abst_un / n_un if n_un else None, "correct_abstentions": abst_un,
        "citation_correct_rate": cite_yes / len(cited) if cites_ok and cited else None,
        "citation_checked": len(cited), "citation_yes": cite_yes, "citation_no": cite_no,
        "uncited_answers": sum(1 for r in answered_ans if not r["citations"]),
        "invalid_citation_answers": sum(1 for r in all_answered if r["invalid_citations"]),
        "hallucination_rate": halluc / len(all_answered) if not miss_ans and not miss_un and all_answered else None,
        "failure_counts": dict(tag_counts), "failure_tags": tags,
        "latency": {"mean_total_ms": _mean(r["timings"].get("total_ms") for r in ok),
                    "mean_total_ms_answered": _mean(r["timings"].get("total_ms") for r in ok if not r["abstained"])},
        "tokens": {"mean_input": _mean((r["usage"] or {}).get("input_tokens") for r in ok if not r["abstained"]),
                   "mean_output": _mean((r["usage"] or {}).get("output_tokens") for r in ok if not r["abstained"])},
        # cost view: averaged over EVERY question (abstentions that skipped the model count as 0), so pipelines compare fairly
        "per_question_cost": _cost_block(ok, prices),
        "gold_coverage": _mean((r.get("gold_docs_covered", 0) / r["gold_docs_total"]) for r in ans if r.get("gold_docs_total")),
        "agent": _agent_block(records, finals, gold_level),
    }


def _cost_block(ok: list[dict], prices: tuple[float, float] | None) -> dict:
    n = len(ok) or 1
    tin = sum((r["usage"] or {}).get("input_tokens") or 0 for r in ok)
    tout = sum((r["usage"] or {}).get("output_tokens") or 0 for r in ok)
    block = {"mean_input_tokens": tin / n, "mean_output_tokens": tout / n, "mean_llm_calls": sum(r.get("n_llm_calls", 0) for r in ok) / n,
             "mean_cost_usd": None, "total_cost_usd": None}
    if prices:
        total = tin * prices[0] / 1e6 + tout * prices[1] / 1e6
        block.update(total_cost_usd=total, mean_cost_usd=total / n)
    return block


def _agent_block(records: list[dict], finals: dict[str, dict], gold_level: str) -> dict | None:
    """Agent-only measurements; None for the simple pipelines."""
    ok = [r for r in records if not r.get("error")]
    if not ok or "retries" not in ok[0]:
        return None
    rewritten = [r for r in ok if (r["retries"] or 0) > 0]
    ans_rew = [r for r in rewritten if r["answerable"]]

    def gold_at_start(r):   # was the gold passage already retrieved before any rewrite?
        first = next((a for a in r.get("attempts", []) if a["attempt"] == 0), None)
        return None if first is None else first[f"gold_{gold_level}_hit"]

    broken = [r for r in ans_rew if gold_at_start(r) is False]            # a rewrite had something real to fix
    fixed = [r for r in ans_rew if r.get(f"gold_in_topk_{gold_level}")]   # gold reached the model after rewriting
    fixed_broken = [r for r in broken if r.get(f"gold_in_topk_{gold_level}")]
    answered_ans = [r for r in ok if r["answerable"] and not r["abstained"]]
    labelled = [r for r in answered_ans if finals[r["id"]]["label"] is not None]
    wrong = [r for r in labelled if finals[r["id"]]["label"] in BAD]
    right = [r for r in labelled if finals[r["id"]]["label"] == "correct"]
    flagged = lambda r: (r["regenerations"] or 0) > 0 or r["grounded"] is False      # noqa: E731  the check objected at least once
    complete = len(labelled) == len(answered_ans)
    return {
        "n_questions": len(ok), "routes": dict(Counter(r["route"] for r in ok)),
        "rewrite_rate": len(rewritten) / len(ok), "questions_rewritten": len(rewritten),
        "rewrites_on_unanswerable": len(rewritten) - len(ans_rew),
        "rewrite_answerable": len(ans_rew), "rewrite_gold_missing_at_start": len(broken),
        "rewrite_fixed": len(fixed), "rewrite_fixed_of_missing": len(fixed_broken),
        "rewrite_fix_rate": len(fixed) / len(ans_rew) if ans_rew else None,
        "mean_retries": _mean(r["retries"] for r in ok), "mean_regenerations": _mean(r["regenerations"] for r in ok),
        "grounding_flagged": sum(1 for r in ok if not r["abstained"] and flagged(r)),
        "low_confidence_answers": sum(1 for r in ok if r.get("low_confidence")),
        "wrong_answers": len(wrong) if complete else None, "wrong_flagged": sum(1 for r in wrong if flagged(r)) if complete else None,
        "grounding_catch_rate": (sum(1 for r in wrong if flagged(r)) / len(wrong)) if complete and wrong else None,
        "correct_answers_flagged": sum(1 for r in right if flagged(r)) if complete else None,
        "grounding_false_alarm_rate": (sum(1 for r in right if flagged(r)) / len(right)) if complete and right else None,
    }


def good_outcomes(m: dict) -> int | None:
    """Questions handled right: a correct answer to an answerable question, or an abstention on an unanswerable one."""
    if m["accuracy_strict"] is None:
        return None
    return m["counts"]["correct"] + m["correct_abstentions"]


def compare_agent(agent: dict, base: dict, min_questions: int = 2) -> dict:
    """Agentic vs the simple pipeline with the SAME chunking. Quality gain is counted in questions; fewer than
    `min_questions` either way is treated as noise (with 30 questions one question is worth 3.3 points)."""
    ga, gb = good_outcomes(agent), good_outcomes(base)
    delta = None if ga is None or gb is None else ga - gb
    verdict = ("labels incomplete" if delta is None else "better" if delta >= min_questions
               else "worse" if delta <= -min_questions else "no clear difference")

    def ratio(a, b):
        return a / b if a is not None and b else None
    ca, cb = agent["per_question_cost"], base["per_question_cost"]
    return {"good_outcomes_agent": ga, "good_outcomes_base": gb, "delta_good_outcomes": delta, "verdict": verdict,
            "latency_x": ratio(agent["latency"]["mean_total_ms"], base["latency"]["mean_total_ms"]),
            "tokens_x": ratio(ca["mean_input_tokens"] + ca["mean_output_tokens"], cb["mean_input_tokens"] + cb["mean_output_tokens"]),
            "llm_calls_agent": ca["mean_llm_calls"], "llm_calls_base": cb["mean_llm_calls"],
            "cost_x": ratio(ca["mean_cost_usd"], cb["mean_cost_usd"])}
