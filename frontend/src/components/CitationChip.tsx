import { cn } from "@/lib/utils";

/** The little [1] button inside an answer. Clicking highlights passage n. */
export function CitationChip({ n, title, active, onClick }:
  { n: number; title?: string; active?: boolean; onClick: (n: number) => void }) {
  return (
    <button type="button" onClick={() => onClick(n)} title={title ? `Passage ${n}: ${title}` : `Passage ${n}`}
      aria-label={`Show passage ${n}`}
      className={cn("mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-md px-1 align-baseline text-xs font-semibold transition-colors",
        active ? "bg-primary text-primary-foreground" : "bg-primary/10 text-primary hover:bg-primary/20")}>
      {n}
    </button>
  );
}
