import { cn } from "@/lib/utils";
import type { Strategy } from "@/lib/api";

const OPTIONS: { value: Strategy; label: string; hint: string }[] = [
  { value: "A", label: "A", hint: "Fixed 500 chars / 50 overlap" },
  { value: "B", label: "B", hint: "Heading-aware, ~1000 / 150" },
];

export function StrategyToggle({ value, onChange }: { value: Strategy; onChange: (s: Strategy) => void }) {
  return (
    <div className="inline-flex rounded-xl border bg-muted p-1" role="group" aria-label="Chunking strategy">
      {OPTIONS.map((o) => (
        <button
          key={o.value}
          type="button"
          title={o.hint}
          onClick={() => onChange(o.value)}
          className={cn(
            "rounded-lg px-3 py-1 text-sm font-medium transition-colors",
            value === o.value ? "bg-card shadow-sm" : "text-muted-foreground hover:text-foreground"
          )}
          aria-pressed={value === o.value}
        >
          Chunking {o.label}
        </button>
      ))}
    </div>
  );
}
