"""Metrics, reporting and the analyze step for the three-pipeline evaluation (no model, no network)."""
import csv
import json
from pathlib import Path

from eval.answer_metrics import build_record, compare_agent, compute_metrics, failure_tag, good_outcomes, resolve
from eval.report import render_results_md

GOLD_DOC, GOLD_SEC = "cors", "Use CORSMiddleware"


def P(rank, doc=GOLD_DOC, sec=GOLD_SEC):
    return {"rank": rank, "chunk_id": f"c{rank}-{doc}", "doc_id": doc, "title": doc, "section_heading": sec, "section_path": sec,
            "text": "t", "score": 0.8, "url": "u"}


def Q(i, answerable=True):
    return {"id": i, "type": "howto", "question": "q", "answerable": answerable, "gold_doc_id": GOLD_DOC if answerable else None,
            "gold_section": [GOLD_SEC] if answerable else None, "reference_answer": "ref" if answerable else None}


def agent_final(answer, passages, dropped=(), retries=0, regen=0, grounded=True, abstained=False, reason=None, cites=(), retrieved=()):
    return {"mode": "agentic", "answer": answer, "citations": [{"n": n, "chunk_id": f"c{n}", "title": "t", "url": "u"} for n in cites],
            "invalid_citations": [], "passages": passages, "dropped": list(dropped), "abstained": abstained, "abstain_reason": reason,
            "low_confidence": grounded is False, "grounded": grounded, "grounding_verified": True, "unsupported_sentences": [],
            "route": "doc_question", "route_reason": "r", "search_query": "q", "sub_queries": [], "retries": retries, "regenerations": regen,
            "top_score": 0.8, "trace": [{"node": "route_question", "summary": "s", "ms": 1.0}], "clarified_with": None,
            "llm_calls": [{"node": "x", "input_tokens": 10, "output_tokens": 5}] * 3, "usage": {"input_tokens": 30, "output_tokens": 15},
            "timings": {"total_ms": 900.0, "llm_calls": 3}, "retrieved": list(retrieved)}


def doc(attempt, rank, doc_id=GOLD_DOC, sec=GOLD_SEC, query="q"):
    return dict(P(rank, doc_id, sec), attempt=attempt, query=query)


def test_build_record_agentic_fields():
    rec = build_record(Q("q1"), agent_final("A [1].", [P(1)], dropped=[P(2, "middleware", "Create a middleware")], retries=1, cites=[1],
                                            retrieved=[doc(0, 1, "middleware", "x"), doc(1, 1)]))
    assert rec["n_llm_calls"] == 3 and rec["retries"] == 1 and rec["gold_in_topk_section"] is True
    assert rec["gold_docs_total"] == 1 and rec["gold_docs_covered"] == 1
    a0, a1 = rec["attempts"]
    assert (a0["attempt"], a0["gold_section_hit"]) == (0, False) and (a1["attempt"], a1["gold_section_hit"]) == (1, True)
    assert rec["dropped"][0]["gold"] is False and rec["gold_in_retrieved_section"] is True and rec["trace"][0]["node"] == "route_question"
    # gold only among the DROPPED passages: it was retrieved but never reached the model
    r2 = build_record(Q("q2"), agent_final("x", [P(1, "middleware", "x")], dropped=[P(2)]))
    assert r2["gold_in_topk_section"] is False and r2["gold_in_retrieved_section"] is True


def test_failure_tags_distinguish_grader_failures():
    grader = build_record(Q("q1"), agent_final("bad", [P(1, "middleware", "x")], dropped=[P(2)]))
    missing = build_record(Q("q2"), agent_final("bad", [P(1, "middleware", "x")]))
    ok = build_record(Q("q3"), agent_final("bad", [P(1)]))
    wrong = {"label": "wrong", "citation_supported": "none"}
    assert failure_tag(grader, wrong) == "grader_failure" and failure_tag(missing, wrong) == "retrieval_failure" and failure_tag(ok, wrong) == "generation_failure"
    ab = build_record(Q("q4"), agent_final("I couldn't find", [], dropped=[P(1)], abstained=True, reason="no_relevant_passages"))
    ab2 = build_record(Q("q5"), agent_final("I couldn't find", [], abstained=True, reason="no_relevant_passages"))
    fin = {"label": "abstained", "citation_supported": "none"}
    assert failure_tag(ab, fin) == "false_abstention:grader" and failure_tag(ab2, fin) == "false_abstention:retrieval"


def labelled(recs, labels):
    return {r["id"]: resolve(r, labels.get(r["id"]), None, False) for r in recs}


def scenario():
    ok = {"label": "correct", "citation_supported": "yes"}
    wrong = {"label": "wrong", "citation_supported": None}
    recs = [
        build_record(Q("q1"), agent_final("A [1].", [P(1)], cites=[1], retrieved=[doc(0, 1)])),                                        # fine first time
        build_record(Q("q2"), agent_final("A [1].", [P(1)], retries=1, cites=[1], retrieved=[doc(0, 1, "x", "y"), doc(1, 1)])),         # rewrite fixed it
        build_record(Q("q3"), agent_final("bad", [P(1, "x", "y")], retries=1, grounded=False, retrieved=[doc(0, 1, "x", "y"), doc(1, 1, "x", "y")])),   # rewrite did not help, check objected
        build_record(Q("q4"), agent_final("bad", [P(1)], regen=1, retrieved=[doc(0, 1)])),                                              # regenerated, still wrong
        build_record(Q("q5", False), agent_final("I couldn't find", [], retries=2, abstained=True, reason="no_relevant_passages", retrieved=[doc(0, 1, "x", "y")])),
        build_record(Q("q6"), agent_final("I couldn't find", [], dropped=[P(1)], abstained=True, reason="no_relevant_passages", retrieved=[doc(0, 1)])),
    ]
    return recs, {"q1": ok, "q2": ok, "q3": wrong, "q4": wrong}


def test_agent_block_measures_rewrites_and_grounding_check():
    recs, labels = scenario()
    m = compute_metrics(recs, labelled(recs, labels), "section", (3.0, 15.0))
    a = m["agent"]
    assert m["labels_complete"] and a["questions_rewritten"] == 3 and a["rewrite_rate"] == 0.5 and a["rewrites_on_unanswerable"] == 1
    assert (a["rewrite_answerable"], a["rewrite_gold_missing_at_start"], a["rewrite_fixed"], a["rewrite_fixed_of_missing"]) == (2, 2, 1, 1)
    assert a["rewrite_fix_rate"] == 0.5
    assert (a["wrong_answers"], a["wrong_flagged"], a["grounding_catch_rate"]) == (2, 2, 1.0)       # regeneration OR grounded=False counts as flagged
    assert (a["correct_answers_flagged"], a["grounding_false_alarm_rate"]) == (0, 0.0)
    assert a["routes"] == {"doc_question": 6} and abs(a["mean_retries"] - (0 + 1 + 1 + 0 + 2 + 0) / 6) < 1e-9
    assert m["failure_counts"]["false_abstention:grader"] == 1 and m["failure_counts"]["generation_failure"] == 1 and m["failure_counts"]["retrieval_failure"] == 1
    c = m["per_question_cost"]                       # 4 answered... but every question used 3 LLM calls / 45 tokens
    assert c["mean_llm_calls"] == 3.0 and c["mean_input_tokens"] == 30 and abs(c["mean_cost_usd"] - (30 * 3 + 15 * 15) / 1e6) < 1e-12
    assert good_outcomes(m) == 3                     # q1, q2 correct + q5 correctly abstained


def test_agent_block_is_not_invented_when_labels_missing():
    recs, labels = scenario()
    labels.pop("q3"); labels.pop("q4")
    m = compute_metrics(recs, labelled(recs, labels))
    a = m["agent"]
    assert not m["labels_complete"] and m["accuracy_strict"] is None and good_outcomes(m) is None
    assert a["grounding_catch_rate"] is None and a["wrong_answers"] is None          # unknown, not zero
    assert a["rewrite_rate"] == 0.5                                                  # automatic measurements still work


def test_simple_pipelines_have_no_agent_block_and_compare_agent_verdicts():
    recs = [build_record(Q("q1"), {"answer": "A [1].", "abstained": False, "abstain_reason": None, "citations": [{"n": 1, "chunk_id": "c", "title": "t", "url": "u"}],
                                   "invalid_citations": [], "top_score": .9, "passages": [P(1)], "timings": {"total_ms": 100.0},
                                   "usage": {"input_tokens": 100, "output_tokens": 10}, "model": "m"})]
    base = compute_metrics(recs, labelled(recs, {"q1": {"label": "correct", "citation_supported": "yes"}}), "section", (3.0, 15.0))
    assert base["agent"] is None and base["per_question_cost"]["mean_llm_calls"] == 1.0

    def fake(correct, abstained, lat, toks):
        m = dict(base)
        m.update(accuracy_strict=0.5, counts={"correct": correct, "partial": 0, "wrong": 0, "hallucinated": 0, "abstained": 0, "answered": 0},
                 correct_abstentions=abstained, latency={"mean_total_ms": lat, "mean_total_ms_answered": lat},
                 per_question_cost={"mean_input_tokens": toks, "mean_output_tokens": 10, "mean_llm_calls": 1.0, "mean_cost_usd": None, "total_cost_usd": None})
        return m
    b = fake(10, 5, 1000.0, 400)
    assert compare_agent(fake(12, 5, 4000.0, 2000), b)["verdict"] == "better"
    assert compare_agent(fake(10, 6, 4000.0, 2000), b)["verdict"] == "no clear difference"      # one question is noise
    assert compare_agent(fake(8, 5, 4000.0, 2000), b)["verdict"] == "worse"
    c = compare_agent(fake(12, 5, 4000.0, 2000), b)
    assert c["delta_good_outcomes"] == 2 and abs(c["latency_x"] - 4.0) < 1e-9 and abs(c["tokens_x"] - (2010 / 410)) < 1e-9
    unl = dict(b, accuracy_strict=None)
    assert compare_agent(unl, b)["verdict"] == "labels incomplete"


def test_conversation_set_file_is_well_formed():
    items = json.loads((Path(__file__).resolve().parents[1] / "eval" / "conversation_set.json").read_text(encoding="utf-8"))["items"]
    assert len(items) == 5 and len({i["id"] for i in items}) == 5
    assert {i["type"] for i in items} == {"multi_part", "follow_up"}
    for i in items:
        assert i["answerable"] and i["gold_doc_id"] and i["gold_section"] and i["reference_answer"] and i["question"]
        if i["type"] == "follow_up":
            assert i["history"][0]["role"] == "user" and i["history"][-1]["role"] == "assistant"
        else:
            assert isinstance(i["gold_doc_id"], list) and len(i["gold_doc_id"]) == 2        # multi-part spans two pages


def test_report_with_three_pipelines_and_conversation_set():
    recs, labels = scenario()
    m = compute_metrics(recs, labelled(recs, labels), "section", (3.0, 15.0))
    m = {k: v for k, v in m.items() if k != "failure_tags"}
    rows = [{"id": r["id"], "type": "howto", "question": "q", "answer": "a", "label": "correct", "failure": None, "top_score": 0.7, "gold_in_topk": True} for r in recs]
    names = {"A": "Simple-A", "B": "Simple-B", "AGENT": "Agentic-B"}
    s = {"timestamp": "T", "answers_ts": "T0", "provisional": False, "label_sources": {"manual": 4}, "pipeline_names": names,
         "label_status": {k: {"complete": True} for k in names},
         "settings": {"k": 5, "threshold": 0.35, "model": "m", "embedding_id": "e", "n_questions": 6, "questions_sha256": "a" * 64,
                      "agent_chunking": "B", "agent_chunking_reason": "better MRR", "prices_per_mtok": {"input": 3, "output": 15}},
         "strategies": {k: m for k in names}, "per_question": {k: rows for k in names}, "retrieval": {},
         "agent_vs_simple": {"baseline": "B", "good_outcomes_agent": 4, "good_outcomes_base": 2, "delta_good_outcomes": 2, "verdict": "better",
                             "latency_x": 4.0, "tokens_x": 5.0, "llm_calls_agent": 3.0, "llm_calls_base": 1.0, "cost_x": 5.0},
         "conversation": {"n_items": 5, "pipeline_names": names, "strategies": {k: m for k in names}, "per_question": {k: rows[:5] for k in names},
                          "agent_vs_simple": None}}
    md = render_results_md(s)
    for needle in ("Simple-A | Simple-B | Agentic-B", "The agent: what it changed", "Grounding-check catch rate", "2 of 2 (100.0%)",
                   "**better**", "Conversation set (separate from the frozen 30)", "Mean cost per question", "chunking B (better MRR)"):
        assert needle in md, needle
    assert "PROVISIONAL" not in md


class _Patch:
    def __init__(self): self.undo = []
    def setattr(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name))); setattr(obj, name, value)


def test_analyze_end_to_end_with_three_pipelines_and_conversation_set(tmp_path, monkeypatch=None):
    from types import SimpleNamespace
    import eval.run_answer_eval as R
    mp = monkeypatch or _Patch()
    res, lab, docs = tmp_path / "results", tmp_path / "labels", tmp_path / "docs"
    for d in (res, lab, docs):
        d.mkdir()
    mp.setattr(R, "RESULTS", res); mp.setattr(R, "LABELS_DIR", lab); mp.setattr(R, "DOCS_DIR", docs)

    def simple_final(good=True):
        return {"answer": "A [1].", "abstained": False, "abstain_reason": None, "citations": [{"n": 1, "chunk_id": "c", "title": "t", "url": "u"}],
                "invalid_citations": [], "top_score": .9, "passages": [P(1)] if good else [P(1, "x", "y")], "timings": {"total_ms": 100.0},
                "usage": {"input_tokens": 100, "output_tokens": 10}, "model": "m"}
    main_q = [Q("q1"), Q("q2"), Q("q3", False)]
    conv_q = [dict(Q("c1"), type="follow_up", history=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}])]
    ts = "20990101T000000Z"
    for kind, qs in (("answers", main_q), ("conv", conv_q)):
        for pipe in ("A", "B", "AGENT"):
            recs = []
            for q in qs:
                if not q["answerable"]:
                    fin = {"answer": "I couldn't find", "abstained": True, "abstain_reason": "low_score", "citations": [], "invalid_citations": [],
                           "top_score": .1, "passages": [P(1, "x", "y")], "timings": {"total_ms": 5.0}, "usage": None, "model": None}
                    if pipe == "AGENT":
                        fin = agent_final("I couldn't find", [], abstained=True, reason="no_relevant_passages", retries=2, retrieved=[doc(0, 1, "x", "y")])
                else:
                    fin = agent_final("A [1].", [P(1)], cites=[1], retrieved=[doc(0, 1)]) if pipe == "AGENT" else simple_final(q["id"] != "q2")
                recs.append(build_record(q, fin))
            R.save_answers(ts, kind, {"strategy": pipe, "set": kind, "mode": "agentic" if pipe == "AGENT" else "simple", "chunking": "B" if pipe == "AGENT" else pipe,
                                      "chunking_reason": "test" if pipe == "AGENT" else None, "timestamp": ts, "k": 5, "threshold": .35, "model": "claude:test",
                                      "embedding_id": "local:x", "retrieval": "vector", "rerank": False, "questions_sha256": "a" * 64,
                                      "n_questions": len(qs), "records": recs})
    # label every answered row "correct"/"yes" in both sets via the real sheet writer + reader
    for kind, fname in (("main", "labels.csv"), ("conv", "conv_labels.csv")):
        R.cmd_sheet(SimpleNamespace(ts=ts, sets=kind))
        sheet = next(lab.glob("*label_sheet.csv" if kind == "main" else "*conv_label_sheet.csv"))
        rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
        for r in rows:
            if not r["label"]:
                r["label"], r["citation_supported"] = "correct", "yes"
        with open(lab / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    R.cmd_analyze(SimpleNamespace(ts=ts, fill_with_llm=False, gold_level="section", price_in=3.0, price_out=15.0))

    summary = json.loads(next(res.glob("*_eval_summary.json")).read_text())
    assert list(summary["pipeline_names"].items()) == [("A", "Simple-A"), ("B", "Simple-B"), ("AGENT", "Agentic-B")]
    assert summary["settings"]["agent_chunking"] == "B" and summary["agent_vs_simple"]["baseline"] == "B"
    agent = summary["strategies"]["AGENT"]
    assert agent["labels_complete"] and agent["accuracy_strict"] == 1.0 and agent["correct_abstention_rate"] == 1.0
    assert agent["per_question_cost"]["mean_llm_calls"] == 3.0 and agent["per_question_cost"]["mean_cost_usd"] > 0
    # B retrieved the wrong page for q2, but a human labelled that answer correct: no failure is recorded for a correct answer
    assert summary["strategies"]["B"]["accuracy_strict"] == 1.0 and summary["strategies"]["B"]["failure_counts"] == {}
    assert summary["per_question"]["AGENT"][0]["trace"] and summary["per_question"]["AGENT"][2]["retries"] == 2
    assert summary["conversation"]["n_items"] == 1 and summary["conversation"]["strategies"]["AGENT"]["accuracy_strict"] == 1.0
    assert summary["conversation"]["per_question"]["AGENT"][0]["history"]
    md = (docs / "RESULTS.md").read_text()
    assert "Agentic-B" in md and "Conversation set" in md and "PROVISIONAL" not in md
