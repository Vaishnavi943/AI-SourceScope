import csv
import os
import tempfile

from eval.answer_metrics import answer_sha, build_record, compute_metrics, failure_tag, read_labels, resolve
from eval.report import render_results_md


def P(rank, doc, sec):
    return {"rank": rank, "chunk_id": f"c{rank}", "doc_id": doc, "title": doc, "section_heading": sec, "section_path": sec,
            "text": "t", "score": 0.8, "url": "u"}


def Q(i, answerable=True, doc="cors", sec="Use CORSMiddleware"):
    return {"id": i, "type": "howto", "question": "q", "answerable": answerable,
            "gold_doc_id": doc if answerable else None, "gold_section": [sec] if answerable else None,
            "reference_answer": "ref" if answerable else None}


def F(answer, abstained=False, reason=None, cites=(), passages=None):
    return {"answer": answer, "abstained": abstained, "abstain_reason": reason, "invalid_citations": [], "top_score": 0.7,
            "citations": [{"n": n, "chunk_id": f"c{n}", "title": "t", "url": "u"} for n in cites],
            "passages": passages if passages is not None else [P(1, "cors", "Use CORSMiddleware")],
            "timings": {"total_ms": 100.0}, "usage": {"input_tokens": 50, "output_tokens": 10}, "model": "m"}


def test_build_record_gold_flags():
    hit = build_record(Q("q1"), F("a [1]", cites=[1]))
    assert hit["gold_in_topk_section"] and hit["rank_section"] == 1 and hit["passages"][0]["gold"]
    miss = build_record(Q("q2"), F("a", passages=[P(1, "middleware", "Create a middleware")]))
    assert miss["gold_in_topk_doc"] is False and miss["gold_in_topk_section"] is False
    assert build_record(Q("q3", answerable=False), F("x"))["gold_in_topk_section"] is None


def test_metrics_and_failure_tags():
    recs = [
        build_record(Q("q1"), F("ok [1]", cites=[1])),                                           # correct
        build_record(Q("q2"), F("meh [1]", cites=[1])),                                          # partial, gold retrieved -> generation
        build_record(Q("q3"), F("bad", passages=[P(1, "middleware", "x")])),                     # wrong, gold missing -> retrieval
        build_record(Q("q4"), F("I couldn't find", abstained=True, reason="low_score")),         # false abstention (threshold)
        build_record(Q("q5", answerable=False), F("made up")),                                   # answered unanswerable
        build_record(Q("q6", answerable=False), F("none", abstained=True, reason="llm")),        # correct abstention
    ]
    man = {"q1": {"label": "correct", "citation_supported": "yes"}, "q2": {"label": "partial", "citation_supported": "no"},
           "q3": {"label": "wrong", "citation_supported": None}, "q5": {"label": "hallucinated", "citation_supported": None}}
    finals = {r["id"]: resolve(r, man.get(r["id"]), None, False) for r in recs}
    assert finals["q3"]["citation_supported"] == "none" and finals["q4"]["label"] == "abstained"
    m = compute_metrics(recs, finals)
    assert m["labels_complete"] and m["n_answerable"] == 4 and m["n_unanswerable"] == 2
    assert m["accuracy_strict"] == 0.25 and m["accuracy_lenient"] == 0.5
    assert m["false_abstention_rate"] == 0.25 and m["correct_abstention_rate"] == 0.5
    assert m["citation_checked"] == 2 and m["citation_correct_rate"] == 0.5 and m["uncited_answers"] == 1
    assert m["hallucination_rate"] == 1 / 4
    t = m["failure_tags"]
    assert t["q1"] is None and t["q2"] == "generation_failure" and t["q3"] == "retrieval_failure"
    assert t["q4"] == "false_abstention:threshold" and t["q5"] == "answered_unanswerable" and t["q6"] is None


def test_incomplete_labels_give_null_not_guesses():
    recs = [build_record(Q("q1"), F("ok [1]", cites=[1]))]
    finals = {"q1": resolve(recs[0], None, None, False)}
    m = compute_metrics(recs, finals)
    assert not m["labels_complete"] and m["accuracy_strict"] is None and m["missing_labels"] == ["q1"]
    llm = {"q1": {"label": "correct", "citation_supported": "yes"}}
    assert resolve(recs[0], None, llm["q1"], False)["label"] is None          # LLM ignored by default
    assert resolve(recs[0], None, llm["q1"], True)["label_source"] == "llm"    # only when explicitly allowed


def test_read_labels_ignores_stale_and_invalid():
    rec = build_record(Q("q1"), F("ok [1]", cites=[1]))
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "id", "answer_sha", "label", "citation_supported"])
        w.writeheader()
        w.writerow({"strategy": "A", "id": "q1", "answer_sha": rec["answer_sha"], "label": "Correct", "citation_supported": "yes"})
        w.writerow({"strategy": "A", "id": "q9", "answer_sha": "x", "label": "correct", "citation_supported": ""})
        w.writerow({"strategy": "B", "id": "q1", "answer_sha": "stale", "label": "wrong", "citation_supported": ""})
    labels, problems, stale = read_labels(path, {"A": [rec], "B": [rec]})
    os.remove(path)
    assert labels["A"]["q1"]["label"] == "correct" and stale == ["B/q1"] and len(problems) == 1


def test_report_renders_and_marks_provisional():
    rec = build_record(Q("q1"), F("ok [1]", cites=[1]))
    fin = {"q1": resolve(rec, {"label": "correct", "citation_supported": "yes"}, None, False)}
    m = compute_metrics([rec], fin)
    m = {k: v for k, v in m.items() if k != "failure_tags"}
    row = {"id": "q1", "type": "howto", "question": "q", "answer": "ok", "label": "correct", "failure": None, "top_score": 0.7, "gold_in_topk": True}
    s = {"timestamp": "T", "answers_ts": "T0", "provisional": True, "label_sources": {"manual": 1},
         "label_status": {"A": {"complete": True}, "B": {"complete": True}},
         "settings": {"k": 5, "threshold": 0.35, "model": "m", "embedding_id": "e", "n_questions": 30, "questions_sha256": "a" * 64},
         "strategies": {"A": m, "B": m}, "per_question": {"A": [row], "B": [row]}, "retrieval": {}}
    md = render_results_md(s)
    assert "PROVISIONAL" in md and "| q1 |" in md and "Headline results" in md
