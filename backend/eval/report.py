"""Render docs/RESULTS.md from an eval summary. Only values present in the summary are printed."""

LABEL_ORDER = ["correct", "partial", "wrong", "hallucinated"]
FAIL_NAMES = {
    "retrieval_failure": "Retrieval failure (gold passage not retrieved)",
    "grader_failure": "Grader failure (gold passage retrieved but dropped by the grader)",
    "generation_failure": "Generation failure (gold passage reached the model, answer still wrong)",
    "false_abstention:retrieval": "False abstention, gold not retrieved",
    "false_abstention:grader": "False abstention, gold dropped by the grader",
    "false_abstention:threshold": "False abstention, blocked by score cut-off",
    "false_abstention:llm_declined": "False abstention, model declined",
    "answered_unanswerable": "Answered an unanswerable question",
    "citation_mismatch": "Correct answer with an unsupported citation",
    "error": "Run error",
}


def pct(num, den=None):
    if num is None:
        return "n/a"
    return f"{num * 100:.1f}%" + (f" ({round(num * den)}/{den})" if den else "")


def f1(x, unit=""):
    return "n/a" if x is None else f"{x:.1f}{unit}"


def mult(x):
    return "n/a" if x is None else f"{x:.1f}x"


def _table(names: dict, keys: list, rows: list[tuple]) -> list[str]:
    out = ["| Metric | " + " | ".join(names[k] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for label, fn in rows:
        out.append(f"| {label} | " + " | ".join(fn(k) for k in keys) + " |")
    return out + [""]


def _headline_rows(S: dict, prices: bool):
    rows = [
        ("Answer accuracy (strict: correct / answerable)", lambda k: pct(S[k]["accuracy_strict"], S[k]["n_answerable"])),
        ("Answer accuracy (lenient: correct + partial)", lambda k: pct(S[k]["accuracy_lenient"], S[k]["n_answerable"])),
        ("Citation correctness (answers with citations)", lambda k: pct(S[k]["citation_correct_rate"], S[k]["citation_checked"] or None)),
        ("Correct abstention (unanswerable)", lambda k: pct(S[k]["correct_abstention_rate"], S[k]["n_unanswerable"] or None)),
        ("False abstention (answerable)", lambda k: pct(S[k]["false_abstention_rate"], S[k]["n_answerable"])),
        ("Hallucinated share of answered questions", lambda k: pct(S[k]["hallucination_rate"])),
        ("Uncited answers (answerable)", lambda k: str(S[k]["uncited_answers"])),
        ("Gold-document coverage (answerable)", lambda k: pct(S[k]["gold_coverage"])),
        ("Mean latency per question", lambda k: "n/a" if S[k]["latency"]["mean_total_ms"] is None else f"{S[k]['latency']['mean_total_ms']:.0f} ms"),
        ("LLM calls per question", lambda k: f1(S[k]["per_question_cost"]["mean_llm_calls"])),
        ("Tokens per question (in / out)", lambda k: f"{S[k]['per_question_cost']['mean_input_tokens']:.0f} / {S[k]['per_question_cost']['mean_output_tokens']:.0f}"),
    ]
    if prices:
        rows.append(("Mean cost per question", lambda k: "n/a" if S[k]["per_question_cost"]["mean_cost_usd"] is None else f"${S[k]['per_question_cost']['mean_cost_usd']:.4f}"))
    return rows


def _agent_section(S: dict, names: dict, avs: dict | None, title: str, total: int) -> list[str]:
    ag = (S.get("AGENT") or {}).get("agent")
    if not ag:
        return []
    out = [f"## {title}", ""]
    if avs:
        b = names[avs["baseline"]]
        out += [f"**Agentic vs {b}** (same chunking): good outcomes = correct answers + correct abstentions, out of {total}.", "",
                "| | Value |", "|---|---|",
                f"| Good outcomes, agent / {b} | {avs['good_outcomes_agent']} / {avs['good_outcomes_base']} |",
                f"| Difference | {avs['delta_good_outcomes']} question(s): **{avs['verdict']}** |",
                f"| Latency vs {b} | {mult(avs['latency_x'])} |", f"| Tokens vs {b} | {mult(avs['tokens_x'])} |",
                f"| LLM calls per question, agent / {b} | {f1(avs['llm_calls_agent'])} / {f1(avs['llm_calls_base'])} |"]
        if avs.get("cost_x") is not None:
            out.append(f"| Cost vs {b} | {mult(avs['cost_x'])} |")
        out += ["", f"A difference of fewer than 2 questions is treated as noise ({100 / total:.1f} points per question).", ""]
    catch = "n/a" if ag["wrong_answers"] is None else "%d of %d (%s)" % (ag["wrong_flagged"], ag["wrong_answers"], pct(ag["grounding_catch_rate"]))
    alarm = "n/a" if ag["correct_answers_flagged"] is None else "%d (%s)" % (ag["correct_answers_flagged"], pct(ag["grounding_false_alarm_rate"]))
    out += ["**What the agent did**", "", "| Behaviour | Value |", "|---|---|",
            f"| Routes | {', '.join(f'{k}: {v}' for k, v in sorted(ag['routes'].items()))} |",
            f"| Questions with a query rewrite | {ag['questions_rewritten']} of {ag['n_questions']} ({pct(ag['rewrite_rate'])}) |",
            f"| Rewrites on unanswerable questions (effort that cannot pay off) | {ag['rewrites_on_unanswerable']} |",
            f"| Rewritten answerable questions where the gold passage then reached the model | {ag['rewrite_fixed']} of {ag['rewrite_answerable']} ({pct(ag['rewrite_fix_rate'])}) |",
            f"| ...of those, gold was missing before the rewrite | {ag['rewrite_fixed_of_missing']} of {ag['rewrite_gold_missing_at_start']} fixed |",
            f"| Mean rewrites / regenerations per question | {f1(ag['mean_retries'])} / {f1(ag['mean_regenerations'])} |",
            f"| Answers the grounding check objected to | {ag['grounding_flagged']} (low confidence at the end: {ag['low_confidence_answers']}) |",
            f"| Grounding-check catch rate (wrong answers it flagged) | {catch} |",
            f"| Grounding-check false alarms (correct answers it flagged) | {alarm} |", ""]
    return out


def render_results_md(s: dict) -> str:
    names = s.get("pipeline_names") or {"A": "Simple-A", "B": "Simple-B"}
    S = s["strategies"]
    keys = [k for k in names if k in S]
    st = s["settings"]
    n = st["n_questions"]
    out = ["# SourceScope: Evaluation Results", ""]
    if s.get("provisional") or not all(v["complete"] for v in s["label_status"].values()):
        out += ["> **PROVISIONAL.** Some answer labels come from an LLM judge or are missing. "
                "Do not publish these answer-quality numbers until every label is manual.", ""]
    agent_note = f"; the agent ran on chunking {st['agent_chunking']} ({st.get('agent_chunking_reason')})" if st.get("agent_chunking") else ""
    out += [f"- Run: `{s['timestamp']}` (answers `{s['answers_ts']}`)",
            f"- Pipelines: {', '.join(names[k] for k in keys)}{agent_note}",
            f"- Answer model: `{st.get('model')}`; embeddings: `{st.get('embedding_id')}`",
            f"- Settings (identical for all pipelines): top-k = {st['k']}, abstention cut-off = {st['threshold']}, "
            f"retrieval = {st.get('retrieval', 'vector')}{' + rerank' if st.get('rerank') else ''}",
            f"- Questions: {n} (frozen, sha256 `{st['questions_sha256'][:12]}`)",
            f"- Label sources: {', '.join(f'{k}: {v}' for k, v in s['label_sources'].items())}", ""]

    out += ["## Headline results", ""] + _table(names, keys, _headline_rows(S, bool(st.get("prices_per_mtok"))))
    out += ["### Label distribution (answerable questions)", ""]
    out += _table(names, keys, [(lab, lambda k, lab=lab: str(S[k]["counts"].get(lab, 0))) for lab in LABEL_ORDER + ["abstained"]])

    r = s.get("retrieval") or {}
    if r.get("A") or r.get("B"):
        out += ["## Retrieval (answerable questions, measured separately from answers)", ""]
        rn = {k: names.get(k, f"Simple-{k}") for k in ("A", "B")}
        rk = [k for k in ("A", "B") if r.get(k)]
        rows = []
        for level in ("doc", "section"):
            for m in ("hit@1", "hit@3", "hit@5", "mrr@10"):
                rows.append((f"{m.upper().replace('HIT', 'Hit')} ({level})", lambda k, key=f"{m}_{level}": f"{r[k]['metrics'][key]:.2f}"))
        out += _table(rn, rk, rows)
        out += ["Doc-level counts a hit when the right page is retrieved; section-level also needs the right heading. "
                "The agent retrieves with the same retriever, then grades the passages.", ""]

    out += _agent_section(S, names, s.get("agent_vs_simple"), "The agent: what it changed", n)

    tags = sorted({t for k in keys for t in S[k]["failure_counts"]})
    out += ["## Failure analysis", ""] + _table(
        names, keys, [(FAIL_NAMES.get(t, t), lambda k, t=t: str(S[k]["failure_counts"].get(t, 0))) for t in tags] or [("(none recorded)", lambda k: "0")])
    for k in keys:
        fails = [q for q in s["per_question"].get(k, []) if q["failure"] and q["failure"] != "citation_mismatch"][:5]
        if not fails:
            continue
        out += [f"### Example failures, {names[k]}", ""]
        for q in fails:
            ans = (q["answer"] or "").replace("\n", " ")
            out += [f"- **{q['id']}** ({FAIL_NAMES.get(q['failure'], q['failure'])}): {q['question']}  ",
                    f"  Answer: {ans[:240]}{'...' if len(ans) > 240 else ''}  ",
                    f"  Top retrieval score {q['top_score'] if q['top_score'] is None else format(q['top_score'], '.2f')}; gold passage reached the model: {q['gold_in_topk']}"]
        out.append("")

    out += ["## Per-question results", "", "| ID | Type | " + " | ".join(names[k] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
    byk = {k: {x["id"]: x for x in s["per_question"].get(k, [])} for k in keys}
    cell = lambda x: "n/a" if not x else ((x["label"] or "unlabeled") + (f" ({x['failure'].split(':')[0]})" if x.get("failure") else ""))  # noqa: E731
    for q in s["per_question"].get(keys[0], []):
        out.append(f"| {q['id']} | {q['type']} | " + " | ".join(cell(byk[k].get(q["id"])) for k in keys) + " |")
    out.append("")

    conv = s.get("conversation")
    if conv:
        cn, CS = conv["pipeline_names"], conv["strategies"]
        ck = [k for k in cn if k in CS]
        out += ["## Conversation set (separate from the frozen 30)", "",
                f"{conv['n_items']} items: multi-part questions and follow-ups that only make sense with the chat history. "
                "Simple pipelines have no memory, so they receive the follow-up exactly as typed; the agent receives the earlier turns. "
                "These items were not used for tuning, but the set is far too small for any rate to mean much.", ""]
        out += _table(cn, ck, [
            ("Answer accuracy (strict)", lambda k: pct(CS[k]["accuracy_strict"], CS[k]["n_answerable"])),
            ("Answer accuracy (lenient)", lambda k: pct(CS[k]["accuracy_lenient"], CS[k]["n_answerable"])),
            ("Gold-document coverage", lambda k: pct(CS[k]["gold_coverage"])),
            ("Citation correctness", lambda k: pct(CS[k]["citation_correct_rate"], CS[k]["citation_checked"] or None)),
            ("False abstention", lambda k: pct(CS[k]["false_abstention_rate"], CS[k]["n_answerable"]))])
        out += ["| ID | Type | " + " | ".join(cn[k] for k in ck) + " |", "|---|---|" + "---|" * len(ck)]
        cb = {k: {x["id"]: x for x in conv["per_question"].get(k, [])} for k in ck}
        for q in conv["per_question"].get(ck[0], []):
            out.append(f"| {q['id']} | {q['type']} | " + " | ".join(cell(cb[k].get(q["id"])) for k in ck) + " |")
        if conv.get("agent_vs_simple"):
            a = conv["agent_vs_simple"]
            out += ["", f"Agent vs {cn[a['baseline']]} on this set: {a['good_outcomes_agent']} vs {a['good_outcomes_base']} good outcomes of {conv['n_items']} -> {a['verdict']}."]
        out.append("")

    out += ["## Method and limits", "",
            f"- {n} questions (20 answerable, 10 unanswerable) written and frozen before tuning; every pipeline answered the same questions with the same retrieval settings.",
            "- The agent uses the chunking that retrieved better, chosen before any answer was generated (so the choice cannot favour the agent).",
            "- Answer labels were assigned by hand against the reference answers (see `eval/labels/LABELING_GUIDE.md`). LLM-judged labels, where used, are marked above and are never final.",
            f"- With {n} questions, one question moves a rate by about {100 / n:.1f} points: differences of a question or two are not meaningful.",
            "- The abstention cut-off was tuned on these same questions, so abstention figures are optimistic.",
            "- Latency and tokens include every LLM call the pipeline made (router, grader, rewriter, answer, verifier for the agent). Embedding and reranking costs are not counted.",
            "- Gold sections were matched by heading text; a hit depends on that matching being right.", ""]
    return "\n".join(out)
