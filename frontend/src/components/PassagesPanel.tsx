import { SourceCard } from "@/components/SourceCard";
import { Card } from "@/components/ui/card";
import type { SearchResult } from "@/lib/api";

export function PassagesPanel({ passages, activeN, cited, title, topScore, threshold, loading, dropped }: {
  passages: SearchResult[]; activeN: number | null; cited: Set<number>; title: string;
  topScore: number | null; threshold: number | null; loading?: boolean; dropped?: SearchResult[];
}) {
  return (
    <div>
      <div className="mb-3 flex items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">{title}</h2>
        {topScore != null && threshold != null && (
          <span className="text-xs text-muted-foreground">top {topScore.toFixed(2)} · cut-off {threshold.toFixed(2)}</span>
        )}
      </div>
      <div className="space-y-3">
        {loading && passages.length === 0 &&
          Array.from({ length: 3 }).map((_, i) => (
            <Card key={i} className="animate-pulse space-y-3 p-4">
              <div className="h-4 w-1/3 rounded bg-muted" /><div className="h-3 w-full rounded bg-muted" /><div className="h-3 w-5/6 rounded bg-muted" />
            </Card>
          ))}
        {passages.map((p) => (
          <SourceCard key={p.chunk_id} result={p} highlighted={activeN === p.rank} cited={cited.has(p.rank)} />
        ))}
      </div>
      {dropped && dropped.length > 0 && (
        <details className="mt-4 rounded-xl border p-3">
          <summary className="cursor-pointer text-sm font-medium">Dropped by the grader ({dropped.length})</summary>
          <div className="mt-3 space-y-3">
            {dropped.map((p) => <SourceCard key={p.chunk_id} result={p} />)}
          </div>
        </details>
      )}
    </div>
  );
}
