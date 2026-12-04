import { cn } from "@/lib/utils";
import { useSettings } from "@/store/useSettings";

const OPTIONS = [
  { value: "simple" as const, label: "Simple", hint: "Retrieve once, answer once" },
  { value: "agentic" as const, label: "Agentic", hint: "Routes, grades passages, rewrites queries, verifies the answer, remembers the chat" },
];

export function ModeToggle() {
  const { mode, setMode } = useSettings();
  return (
    <div className="inline-flex rounded-xl border bg-muted p-1" role="group" aria-label="Answering mode">
      {OPTIONS.map((o) => (
        <button key={o.value} type="button" title={o.hint} aria-pressed={mode === o.value} onClick={() => setMode(o.value)}
          className={cn("rounded-lg px-3 py-1 text-sm font-medium transition-colors", mode === o.value ? "bg-card shadow-sm" : "text-muted-foreground hover:text-foreground")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
