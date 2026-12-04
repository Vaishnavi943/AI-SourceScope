import { useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle } from "lucide-react";
import { Card } from "@/components/ui/card";
import { ComparisonChart, type ChartDatum, type ChartSeries } from "@/components/ComparisonChart";
import { FailureList, QuestionTable } from "@/components/QuestionTable";
import { getAblation, getEvalResults, type AblationSummary, type AnswerMetrics, type EvalSummary, type PipelineKey } from "@/lib/api";
import { FAIL_NAMES, mult, pct } from "@/lib/evalLabels";
import { cn } from "@/lib/utils";

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <section className="mt-10">
      <h2 className="text-lg font-semibold tracking-tight">{title}</h2>
      {hint && <p className="mt-1 text-sm text-muted-foreground">{hint}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}

function MetricsTable({ columns, rows }: { columns: string[]; rows: string[][] }) {
  return (
    <Card className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead><tr className="border-b text-left text-xs text-muted-foreground">
          <th className="p-3 font-medium">Metric</th>{columns.map((c) => <th key={c} className="p-3 font-medium">{c}</th>)}</tr></thead>
        <tbody>
          {rows.map(([name, ...cells]) => (
            <tr key={name} className="border-b last:border-0"><td className="p-3">{name}</td>{cells.map((c, i) => <td key={i} className="p-3 tabular-nums">{c}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

const ms = (v: number | null) => (v == null ? "n/a" : `${Math.round(v)} ms`);
type Metrics = Record<PipelineKey, AnswerMetrics>;

function headlineRows(S: Metrics, keys: string[], prices: boolean): string[][] {
  const row = (label: string, f: (m: AnswerMetrics) => string) => [label, ...keys.map((k) => f(S[k]))];
  const rows = [
    row("Answer accuracy (strict: correct / answerable)", (m) => pct(m.accuracy_strict, m.n_answerable)),
    row("Answer accuracy (lenient: correct + partial)", (m) => pct(m.accuracy_lenient, m.n_answerable)),
    row("Citation correctness", (m) => pct(m.citation_correct_rate, m.citation_checked || undefined)),
    row("Correct abstention (unanswerable)", (m) => pct(m.correct_abstention_rate, m.n_unanswerable || undefined)),
    row("False abstention (answerable)", (m) => pct(m.false_abstention_rate, m.n_answerable)),
    row("Hallucinated share of answers", (m) => pct(m.hallucination_rate)),
    row("Uncited answers", (m) => String(m.uncited_answers)),
    row("Mean latency per question", (m) => ms(m.latency.mean_total_ms)),
    row("LLM calls per question", (m) => m.per_question_cost.mean_llm_calls.toFixed(1)),
    row("Tokens per question (in / out)", (m) => `${Math.round(m.per_question_cost.mean_input_tokens)} / ${Math.round(m.per_question_cost.mean_output_tokens)}`),
  ];
  if (prices) rows.push(row("Mean cost per question", (m) => (m.per_question_cost.mean_cost_usd == null ? "n/a" : `$${m.per_question_cost.mean_cost_usd.toFixed(4)}`)));
  return rows;
}

const VERDICT_STYLE: Record<string, string> = {
  better: "text-emerald-700 dark:text-emerald-400", worse: "text-red-700 dark:text-red-400",
  mixed: "text-amber-700 dark:text-amber-400", baseline: "text-muted-foreground", "no clear difference": "text-muted-foreground",
};

function Ablation({ data }: { data: AblationSummary }) {
  return (
    <div className="space-y-4">
      {(Object.entries(data.strategies) as [string, NonNullable<AblationSummary["strategies"]["A"]>][]).map(([s, st]) => (
        <Card key={s} className="overflow-x-auto">
          <p className="border-b p-3 text-sm font-semibold">Chunking {s} <span className="font-normal text-muted-foreground">· recommended: {st.recommended}</span></p>
          <table className="w-full text-sm">
            <thead><tr className="border-b text-left text-xs text-muted-foreground">
              {["Config", "Hit@1", "Hit@3", "Hit@5", "MRR@10", "Latency", "Verdict"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
            <tbody>
              {st.rows.map((r) => (
                <tr key={r.config} className="border-b last:border-0">
                  <td className="p-3 font-medium">{r.config}</td>
                  <td className="p-3 tabular-nums">{r["hit@1"].toFixed(2)}</td><td className="p-3 tabular-nums">{r["hit@3"].toFixed(2)}</td>
                  <td className="p-3 tabular-nums">{r["hit@5"].toFixed(2)}</td><td className="p-3 tabular-nums">{r["mrr@10"].toFixed(3)}</td>
                  <td className="p-3 tabular-nums">{r.mean_ms == null ? "n/a" : `${Math.round(r.mean_ms)} ms`}{r.latency_x && r.config !== "vector" ? ` (${r.latency_x.toFixed(1)}x)` : ""}</td>
                  <td className={cn("p-3", VERDICT_STYLE[r.verdict])}>{r.verdict}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      ))}
      <p className="text-xs text-muted-foreground">
        Section-level metrics on {data.n_answerable} answerable questions; one question moves Hit@k by 0.05, so small differences are noise.
        Reranker: {data.reranker_model}, candidate pool {data.candidate_pool}. A change is kept only if it clearly improves results.
      </p>
    </div>
  );
}

function AgentSection({ data, avs, metrics, names, total }: { data: EvalSummary; avs: EvalSummary["agent_vs_simple"]; metrics: Metrics; names: Record<string, string>; total: number }) {
  const ag = metrics.AGENT?.agent;
  if (!ag) return null;
  const catchText = ag.wrong_answers == null ? "n/a (labels incomplete)" : `${ag.wrong_flagged} of ${ag.wrong_answers} (${pct(ag.grounding_catch_rate)})`;
  const alarmText = ag.correct_answers_flagged == null ? "n/a" : `${ag.correct_answers_flagged} (${pct(ag.grounding_false_alarm_rate)})`;
  return (
    <div className="space-y-4">
      {avs && (
        <Card className="p-4 text-sm">
          <p className="font-medium">
            Agentic vs {names[avs.baseline]} (same chunking): {avs.good_outcomes_agent ?? "n/a"} vs {avs.good_outcomes_base ?? "n/a"} good outcomes of {total}
            {" "}→ <span className={cn("font-semibold", VERDICT_STYLE[avs.verdict])}>{avs.verdict}</span>
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            A good outcome is a correct answer to an answerable question or an abstention on an unanswerable one. Fewer than 2 questions either way is noise.
          </p>
          <p className="mt-2">Cost of the agent: <b>{mult(avs.latency_x)}</b> latency, <b>{mult(avs.tokens_x)}</b> tokens, {avs.llm_calls_agent.toFixed(1)} vs {avs.llm_calls_base.toFixed(1)} LLM calls per question{avs.cost_x != null && <>, <b>{mult(avs.cost_x)}</b> cost</>}.</p>
        </Card>
      )}
      <MetricsTable columns={["Value"]} rows={[
        ["Routes", Object.entries(ag.routes).map(([k, v]) => `${k}: ${v}`).join(", ")],
        ["Questions with a query rewrite", `${ag.questions_rewritten} of ${ag.n_questions} (${pct(ag.rewrite_rate)})`],
        ["Rewrites on unanswerable questions", String(ag.rewrites_on_unanswerable)],
        ["Rewritten answerable: gold then reached the model", `${ag.rewrite_fixed} of ${ag.rewrite_answerable} (${pct(ag.rewrite_fix_rate)})`],
        ["...gold missing before the rewrite, fixed by it", `${ag.rewrite_fixed_of_missing} of ${ag.rewrite_gold_missing_at_start}`],
        ["Mean rewrites / regenerations per question", `${(ag.mean_retries ?? 0).toFixed(2)} / ${(ag.mean_regenerations ?? 0).toFixed(2)}`],
        ["Answers the grounding check objected to", `${ag.grounding_flagged} (low confidence at the end: ${ag.low_confidence_answers})`],
        ["Grounding-check catch rate (wrong answers flagged)", catchText],
        ["Grounding-check false alarms (correct answers flagged)", alarmText],
      ]} />
      <p className="text-xs text-muted-foreground">
        Agent chunking {data.settings.agent_chunking}: {data.settings.agent_chunking_reason}. The choice was made from retrieval results before any answers existed.
      </p>
    </div>
  );
}

function ConversationSection({ conv }: { conv: NonNullable<EvalSummary["conversation"]> }) {
  const keys = Object.keys(conv.pipeline_names).filter((k) => conv.strategies[k]);
  const names = keys.map((k) => conv.pipeline_names[k]);
  const row = (label: string, f: (m: AnswerMetrics) => string) => [label, ...keys.map((k) => f(conv.strategies[k]))];
  return (
    <div className="space-y-4">
      <MetricsTable columns={names} rows={[
        row("Answer accuracy (strict)", (m) => pct(m.accuracy_strict, m.n_answerable)),
        row("Gold-document coverage", (m) => pct(m.gold_coverage)),
        row("Citation correctness", (m) => pct(m.citation_correct_rate, m.citation_checked || undefined)),
        row("False abstention", (m) => pct(m.false_abstention_rate, m.n_answerable)),
      ]} />
      <QuestionTable names={conv.pipeline_names} perQuestion={conv.per_question} />
      <p className="text-xs text-muted-foreground">Only {conv.n_items} items, so treat this as a demonstration, not a measurement. Simple pipelines have no memory: they receive each follow-up exactly as typed.</p>
    </div>
  );
}

function Dashboard({ data }: { data: EvalSummary }) {
  const [level, setLevel] = useState<"section" | "doc">("section");
  const names = data.pipeline_names;
  const keys = Object.keys(names).filter((k) => data.strategies[k]);
  const S = data.strategies;
  const series: ChartSeries[] = keys.map((k) => ({ key: k, name: names[k] }));
  const incomplete = Object.values(data.label_status).some((s) => !s.complete);

  const retrievalSeries: ChartSeries[] = (["A", "B"] as const).filter((k) => data.retrieval[k]).map((k) => ({ key: k, name: names[k] ?? `Simple-${k}` }));
  const retrievalData: ChartDatum[] = (["hit@1", "hit@3", "hit@5", "mrr@10"] as const).map((k) => ({
    name: k === "mrr@10" ? "MRR@10" : `Hit@${k.slice(4)}`,
    A: data.retrieval.A?.metrics[`${k}_${level}`] ?? null,
    B: data.retrieval.B?.metrics[`${k}_${level}`] ?? null,
  }));
  const pick = (f: (m: AnswerMetrics) => number | null) => Object.fromEntries(keys.map((k) => [k, f(S[k])]));
  const answerData: ChartDatum[] = [
    { name: "Strict acc.", ...pick((m) => m.accuracy_strict) },
    { name: "Lenient acc.", ...pick((m) => m.accuracy_lenient) },
    { name: "Citations", ...pick((m) => m.citation_correct_rate) },
    { name: "Abstain ✓", ...pick((m) => m.correct_abstention_rate) },
    { name: "False abstain", ...pick((m) => m.false_abstention_rate) },
  ];
  const failTypes = [...new Set(keys.flatMap((k) => Object.keys(S[k].failure_counts)))];

  return (
    <>
      {(data.provisional || incomplete) && (
        <Card className="mt-6 flex items-start gap-3 border-amber-500/40 bg-amber-500/10 p-4 text-sm">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
          <p>
            <b>Provisional.</b>{" "}
            {data.provisional ? "Some labels come from an LLM judge, which is never final. " : ""}
            {incomplete ? "Some answers are not labelled yet, so those metrics show n/a. " : ""}
            Finish the manual labels and re-run <code>analyze</code> before quoting these numbers.
          </p>
        </Card>
      )}

      <p className="mt-6 text-xs text-muted-foreground">
        Run {data.timestamp} · model {data.settings.model} · retrieval {data.settings.retrieval ?? "vector"}{data.settings.rerank ? " + rerank" : ""} · embeddings {data.settings.embedding_id} · top-{data.settings.k} · cut-off {data.settings.threshold} ·{" "}
        {data.settings.n_questions} questions · labels: {Object.entries(data.label_sources).map(([k, v]) => `${k} ${v}`).join(", ") || "none"}
      </p>

      <Section title="Headline results" hint="Same 30 questions, same settings, three pipelines. Every number comes from the evaluation scripts.">
        <MetricsTable columns={keys.map((k) => names[k])} rows={headlineRows(S, keys, Boolean(data.settings.prices_per_mtok))} />
      </Section>

      <Section title="Answer quality and abstention" hint="Higher is better, except false abstention (lower is better).">
        <Card className="p-4"><ComparisonChart data={answerData} series={series} /></Card>
      </Section>

      {S.AGENT?.agent && (
        <Section title="Does the agent help?" hint="The agent is compared with the simple pipeline that uses the same chunking, including what it costs in time and tokens.">
          <AgentSection data={data} avs={data.agent_vs_simple} metrics={S} names={names} total={data.settings.n_questions} />
        </Section>
      )}

      <Section title="Retrieval" hint="Measured on the 20 answerable questions, separately from answer quality. The agent uses the same retriever, then grades what it finds.">
        <Card className="p-4">
          <div className="mb-3 flex gap-2" role="group" aria-label="Hit level">
            {(["section", "doc"] as const).map((l) => (
              <button key={l} type="button" onClick={() => setLevel(l)} aria-pressed={level === l}
                      className={cn("rounded-full border px-3 py-1 text-xs", level === l ? "border-primary bg-primary/10 text-primary" : "hover:bg-muted")}>
                {l === "section" ? "Section-level (strict)" : "Doc-level (lenient)"}
              </button>
            ))}
          </div>
          {retrievalSeries.length > 0 ? <ComparisonChart data={retrievalData} series={retrievalSeries} percent={false} />
            : <p className="text-sm text-muted-foreground">No retrieval results found. Run <code>python eval/run_retrieval_eval.py</code>, then <code>analyze</code> again.</p>}
        </Card>
      </Section>

      <Section title="Failure analysis" hint="Each wrong answer is tagged: gold never retrieved (retrieval), retrieved but dropped by the grader (agent only), or it reached the model and was still misread (generation).">
        <MetricsTable columns={keys.map((k) => names[k])} rows={failTypes.length ? failTypes.map((t) => [FAIL_NAMES[t] ?? t, ...keys.map((k) => String(S[k].failure_counts[t] ?? 0))]) : [["No failures recorded", ...keys.map(() => "0")]]} />
        <div className="mt-5"><FailureList names={names} perQuestion={data.per_question} /></div>
      </Section>

      <Section title="Per-question results" hint="Click a row for every pipeline's answer and the exact passages. Agent rows include the saved trace and the path through the graph.">
        <QuestionTable names={names} perQuestion={data.per_question} />
      </Section>

      {data.conversation && (
        <Section title="Conversation set" hint="A separate, small set of multi-part questions and follow-ups. Not part of the frozen 30.">
          <ConversationSection conv={data.conversation} />
        </Section>
      )}
    </>
  );
}

export default function Eval() {
  const { data, isPending, error } = useQuery({ queryKey: ["eval-results"], queryFn: getEvalResults, retry: false });
  const ablation = useQuery({ queryKey: ["eval-ablation"], queryFn: getAblation, retry: false });
  return (
    <div className="mx-auto max-w-4xl px-4 py-8 pb-16">
      <h1 className="text-2xl font-semibold tracking-tight">Evaluation Lab</h1>
      <p className="mt-1 text-sm text-muted-foreground">Simple RAG (chunking A and B) vs the LangGraph agent on 30 fixed questions: retrieval and answers measured separately, failures included.</p>
      {isPending && <Card className="mt-6 h-40 animate-pulse" />}
      {error && (
        <Card className="mt-6 space-y-2 p-5 text-sm">
          <p className="font-medium">{(error as Error).message}</p>
          <pre className="overflow-x-auto rounded-lg bg-muted p-3 text-xs">{`python eval/run_retrieval_eval.py
python eval/run_answer_eval.py run
python eval/run_answer_eval.py sheet   # label by hand
python eval/run_answer_eval.py analyze`}</pre>
        </Card>
      )}
      {data && <Dashboard data={data} />}
      {ablation.data && (
        <Section title="Retrieval upgrades: hybrid search and reranker" hint="Each option was tested against plain vector search on the same questions, including its latency cost.">
          <Ablation data={ablation.data} />
        </Section>
      )}
    </div>
  );
}
