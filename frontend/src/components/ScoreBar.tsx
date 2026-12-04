import { cn } from "@/lib/utils";

/** Visual 0-1 similarity score. Width = score; the number is always shown too. */
export function ScoreBar({ score, className }: { score: number; className?: string }) {
  const pct = Math.round(Math.max(0, Math.min(1, score)) * 100);
  return (
    <div className={cn("flex items-center gap-2", className)} title={`Similarity ${score.toFixed(3)}`}>
      <div className="h-1.5 w-24 overflow-hidden rounded-full bg-muted" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
        <div className="h-full rounded-full bg-primary" style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs tabular-nums text-muted-foreground">{score.toFixed(2)}</span>
    </div>
  );
}
