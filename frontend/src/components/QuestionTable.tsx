import { useMemo, useState } from "react";
import { ChevronDown } from "lucide-react";
import { Card } from "@/components/ui/card";
import { GraphPanel } from "@/components/GraphPanel";
import { SourceCard } from "@/components/SourceCard";
import { NODE_LABELS } from "@/lib/agentGraph";
import { FAIL_NAMES, LABEL_STYLE } from "@/lib/evalLabels";
import type { EvalRow, PipelineKey } from "@/lib/api";
import { cn } from "@/lib/utils";

type Names = Record<PipelineKey, string>;
type PerQuestion = Record<PipelineKey, EvalRow[]>;

export function LabelBadge({ row }: { row?: EvalRow }) {
  if (!row) return <span className="text-xs text-muted-foreground">-</span>;
  const label = row.label;
  return (
    <span className={cn("inline-block rounded-full px-2 py-0.5 text-xs font-medium",
      label ? LABEL_STYLE[label] : "border border-dashed text-muted-foreground")}>
      {label ?? (row.error ? "error" : "unlabeled")}
      {row.label_source === "llm" && " (LLM)"}
    </span>
  );
}

/** What the agent did on this question: the saved trace (the "trace link") and the path through the graph. */
function AgentTrace({ row }: { row: EvalRow }) {
  const [graph, setGraph] = useState(false);
  const trace = row.trace ?? [];
  return (
    <div className="space-y-2 rounded-xl border p-3 text-xs">
      <p className="text-muted-foreground">
        route <b className="text-foreground">{row.route}</b> · {row.retries ?? 0} rewrite(s) · {row.regenerations ?? 0} regeneration(s) · grounded{" "}
        <b className="text-foreground">{row.grounded === null || row.grounded === undefined ? "not checked" : row.grounded ? "yes" : "no"}</b>
        {row.low_confidence && " · low confidence"}
      </p>
      {row.search_query && row.search_query !== row.question && <p className="text-muted-foreground">Searched as: <span className="text-foreground">“{row.search_query}”</span></p>}
      {(row.sub_queries?.length ?? 0) > 0 && <p className="text-muted-foreground">Sub-queries: <span className="text-foreground">{row.sub_queries!.join(" | ")}</span></p>}
      <ol className="space-y-1">
        {trace.map((t, i) => (
          <li key={i} className="flex justify-between gap-3"><span><b>{NODE_LABELS[t.node] ?? t.node}</b> <span className="text-muted-foreground">{t.summary}</span></span><span className="shrink-0 tabular-nums text-muted-foreground">{Math.round(t.ms)} ms</span></li>
        ))}
      </ol>
      {trace.length > 0 && (
        <button type="button" className="font-medium text-primary hover:underline" onClick={() => setGraph((v) => !v)}>{graph ? "Hide path" : "Show path through the graph"}</button>
      )}
      {graph && <GraphPanel order={trace.map((t) => t.node)} finished height={420} />}
    </div>
  );
}

/** Answer, citations and the exact passages for one pipeline: this is how you see WHY it failed. */
export function PipelineDetail({ name, row }: { name: string; row: EvalRow }) {
  const [showPassages, setShowPassages] = useState(false);
  const cited = new Set(row.citations.map((c) => c.n));
  const dropped = row.dropped ?? [];
  return (
    <div className="min-w-0 space-y-2">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-semibold">{name}</span><LabelBadge row={row} />
        {row.failure && <span className="text-muted-foreground">{FAIL_NAMES[row.failure] ?? row.failure}</span>}
      </div>
      <p className="whitespace-pre-wrap break-words rounded-lg bg-muted p-3 text-sm">{row.error ?? (row.answer || "(empty)")}</p>
      <p className="text-xs text-muted-foreground">
        top score {row.top_score?.toFixed(2) ?? "-"} · gold passage reached the model: {row.gold_in_topk == null ? "n/a" : row.gold_in_topk ? "yes" : "no"}
        {row.gold_in_retrieved != null && row.gold_in_topk === false && ` (retrieved: ${row.gold_in_retrieved ? "yes, dropped by the grader" : "no"})`}
        {row.citation_supported && ` · citations: ${row.citation_supported}`}
        {row.invalid_citations.length > 0 && ` · invalid citations: ${row.invalid_citations.join(", ")}`}
        {row.total_ms != null && ` · ${Math.round(row.total_ms)} ms`}{row.n_llm_calls ? ` · ${row.n_llm_calls} LLM call(s)` : ""}
      </p>
      {row.trace && <AgentTrace row={row} />}
      <button type="button" className="text-xs font-medium text-primary hover:underline" onClick={() => setShowPassages((v) => !v)}>
        {showPassages ? "Hide passages" : `Show ${row.passages.length} passages${dropped.length ? ` (+ ${dropped.length} dropped)` : ""}`}
      </button>
      {showPassages && (
        <div className="space-y-2">
          {row.passages.map((p) => <SourceCard key={p.chunk_id} result={p} gold={p.gold} cited={cited.has(p.rank)} />)}
          {dropped.map((p) => <SourceCard key={`d-${p.chunk_id}`} result={p} gold={p.gold} />)}
        </div>
      )}
    </div>
  );
}

type Merged = { id: string; type: string; question: string; answerable: boolean; reference: string | null; history: EvalRow["history"]; rows: Record<PipelineKey, EvalRow | undefined> };
type Filter = "all" | "failures" | "abstained" | "answerable" | "unanswerable";
const FILTERS: { value: Filter; label: string }[] = [
  { value: "all", label: "All" }, { value: "failures", label: "Failures" }, { value: "abstained", label: "Abstained" },
  { value: "answerable", label: "Answerable" }, { value: "unanswerable", label: "Unanswerable" },
];

function merge(per: PerQuestion): Merged[] {
  const map = new Map<string, Merged>();
  for (const [key, rows] of Object.entries(per)) {
    for (const r of rows) {
      const m = map.get(r.id) ?? { id: r.id, type: r.type, question: r.question, answerable: r.answerable, reference: r.reference_answer, history: r.history, rows: {} };
      m.rows[key] = r;
      map.set(r.id, m);
    }
  }
  return [...map.values()];
}

function Row({ m, names }: { m: Merged; names: Names }) {
  const [open, setOpen] = useState(false);
  const keys = Object.keys(names);
  return (
    <Card>
      <button type="button" onClick={() => setOpen((v) => !v)} aria-expanded={open}
              className="grid w-full grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-3 p-3 text-left sm:grid-cols-[auto_minmax(0,1fr)_auto_auto_auto]">
        <span className="text-xs font-semibold tabular-nums">{m.id}</span>
        <span className="truncate text-sm">{m.question}</span>
        <span className="hidden text-xs text-muted-foreground sm:block">{m.type}</span>
        <span className="flex flex-col items-end gap-1">
          {keys.map((k) => <span key={k} className="flex items-center gap-1 text-[11px] text-muted-foreground">{names[k]} <LabelBadge row={m.rows[k]} /></span>)}
        </span>
        <ChevronDown className={cn("hidden h-4 w-4 transition-transform sm:block", open && "rotate-180")} aria-hidden />
      </button>
      {open && (
        <div className="space-y-4 border-t p-4">
          {m.history && m.history.length > 0 && (
            <div className="rounded-lg bg-muted p-3 text-xs">
              <p className="mb-1 font-medium">Earlier in the conversation (given to the agent only)</p>
              {m.history.map((h, i) => <p key={i} className="text-muted-foreground"><b>{h.role === "user" ? "User" : "Assistant"}:</b> {h.content}</p>)}
            </div>
          )}
          <p className="text-sm"><span className="font-medium">Question:</span> {m.question}</p>
          <p className="text-sm text-muted-foreground"><span className="font-medium text-foreground">Reference:</span> {m.reference ?? "(unanswerable: the correct behaviour is to abstain)"}</p>
          <div className={cn("grid gap-4", keys.length > 2 ? "xl:grid-cols-3 md:grid-cols-2" : "md:grid-cols-2")}>
            {keys.map((k) => m.rows[k] && <PipelineDetail key={k} name={names[k]} row={m.rows[k]!} />)}
          </div>
        </div>
      )}
    </Card>
  );
}

export function QuestionTable({ names, perQuestion }: { names: Names; perQuestion: PerQuestion }) {
  const [filter, setFilter] = useState<Filter>("all");
  const rows = useMemo(() => merge(perQuestion), [perQuestion]);
  const any = (m: Merged, f: (r: EvalRow) => boolean) => Object.values(m.rows).some((r) => r && f(r));
  const shown = rows.filter((m) => {
    if (filter === "failures") return any(m, (r) => Boolean(r.failure));
    if (filter === "abstained") return any(m, (r) => Boolean(r.abstained));
    if (filter === "answerable") return m.answerable;
    if (filter === "unanswerable") return !m.answerable;
    return true;
  });
  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-2">
        {FILTERS.map((f) => (
          <button key={f.value} type="button" onClick={() => setFilter(f.value)} aria-pressed={filter === f.value}
                  className={cn("rounded-full border px-3 py-1 text-xs", filter === f.value ? "border-primary bg-primary/10 text-primary" : "hover:bg-muted")}>
            {f.label}
          </button>
        ))}
        <span className="ml-auto self-center text-xs text-muted-foreground">{shown.length} of {rows.length}</span>
      </div>
      <div className="space-y-2">
        {shown.map((m) => <Row key={m.id} m={m} names={names} />)}
        {shown.length === 0 && <Card className="p-4 text-sm text-muted-foreground">Nothing matches this filter.</Card>}
      </div>
    </div>
  );
}

/** Each failure on its own, with the passages one click away. */
export function FailureList({ names, perQuestion }: { names: Names; perQuestion: PerQuestion }) {
  const items = Object.keys(names).flatMap((k) => (perQuestion[k] ?? []).filter((r) => r.failure).map((r) => ({ k, r })));
  if (items.length === 0) return <Card className="p-4 text-sm text-muted-foreground">No failures recorded for the labelled answers.</Card>;
  return (
    <div className="space-y-3">
      {items.map(({ k, r }) => (
        <Card key={`${k}-${r.id}`} className="space-y-2 p-4">
          <p className="text-sm"><span className="font-semibold">{r.id}</span> · <span className="text-muted-foreground">{r.question}</span></p>
          <PipelineDetail name={names[k]} row={r} />
        </Card>
      ))}
    </div>
  );
}
