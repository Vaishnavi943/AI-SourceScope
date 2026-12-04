import { useState } from "react";
import { ExternalLink } from "lucide-react";
import { Card } from "@/components/ui/card";
import { ScoreBar } from "@/components/ScoreBar";
import { cn } from "@/lib/utils";
import type { SearchResult } from "@/lib/api";

/** One retrieved passage. Reused on /search now and in the /ask passages panel later. */
export function SourceCard({ result, highlighted = false, cited = false, gold = false }: { result: SearchResult; highlighted?: boolean; cited?: boolean; gold?: boolean }) {
  const [expanded, setExpanded] = useState(false); // useState: remembers UI state between renders
  const long = result.text.length > 320;
  // How this passage was ranked (only shown when hybrid search / reranking produced these numbers).
  const trace = [
    result.vector_rank != null && `vector #${result.vector_rank}`,
    result.bm25_rank != null && `BM25 #${result.bm25_rank}`,
    result.rerank_score != null && `rerank ${result.rerank_score.toFixed(2)}`,
  ].filter(Boolean) as string[];
  return (
    <Card id={`passage-${result.rank}`} className={cn("p-4 transition-shadow", highlighted && "ring-2 ring-primary", result.relevant === false && "opacity-80")}>
      <div className="flex items-start gap-3">
        <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-xs font-semibold text-primary">
          {result.rank}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
            <a href={result.url} target="_blank" rel="noreferrer"
               className="inline-flex items-center gap-1 text-sm font-semibold hover:text-primary">
              {result.title}
              <ExternalLink className="h-3.5 w-3.5" aria-hidden />
            </a>
            {gold && <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-400">gold section</span>}
            {result.relevant !== undefined && (
              <span className={cn("rounded-full px-2 py-0.5 text-[11px] font-medium",
                result.relevant ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400" : "bg-muted text-muted-foreground")}>
                {result.relevant ? "kept" : "dropped"}
              </span>
            )}
            {cited && <span className="rounded-full bg-primary/10 px-2 py-0.5 text-[11px] font-medium text-primary">cited</span>}
            <ScoreBar score={result.score} />
          </div>
          <p className="mt-0.5 text-xs text-muted-foreground">{result.section_path || result.section_heading}</p>
          {result.relevant !== undefined && result.reason && <p className="mt-1 text-[11px] text-muted-foreground">Grader: {result.reason}</p>}
          {trace.length > 0 && <p className="mt-1 text-[11px] text-muted-foreground">{trace.join(" · ")}</p>}
          <p className={cn("mt-3 whitespace-pre-wrap break-words text-sm leading-relaxed", !expanded && long && "line-clamp-5")}>
            {result.text}
          </p>
          {long && (
            <button type="button" onClick={() => setExpanded((v) => !v)}
                    className="mt-2 text-xs font-medium text-primary hover:underline">
              {expanded ? "Show less" : "Show more"}
            </button>
          )}
        </div>
      </div>
    </Card>
  );
}
