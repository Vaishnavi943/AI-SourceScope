import { useEffect, useRef, useState } from "react";
import { Settings } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { StrategyToggle } from "@/components/StrategyToggle";
import { useSettings } from "@/store/useSettings";

export function SettingsPopover() {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const { strategy, topK, debug, retrieval, rerank, setStrategy, setTopK, setDebug, setRetrieval, setRerank } = useSettings();

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!wrapRef.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDown); document.removeEventListener("keydown", onKey); };
  }, [open]);

  return (
    <div className="relative" ref={wrapRef}>
      <Button type="button" variant="outline" size="icon" className="h-11 w-11" onClick={() => setOpen((o) => !o)}
              aria-label="Settings" aria-expanded={open}><Settings className="h-4 w-4" /></Button>
      {open && (
        <Card className="absolute right-0 z-20 mt-2 w-72 space-y-4 p-4 shadow-lg">
          <div><p className="mb-2 text-xs font-medium text-muted-foreground">Chunking strategy</p>
            <StrategyToggle value={strategy} onChange={setStrategy} /></div>
          <div>
            <p className="mb-2 text-xs font-medium text-muted-foreground">Retrieval</p>
            <div className="inline-flex rounded-xl border bg-muted p-1" role="group" aria-label="Retrieval mode">
              {(["vector", "hybrid"] as const).map((m) => (
                <button key={m} type="button" onClick={() => setRetrieval(m)} aria-pressed={retrieval === m}
                  title={m === "hybrid" ? "BM25 keywords + vectors, merged with Reciprocal Rank Fusion" : "Vector similarity only"}
                  className={`rounded-lg px-3 py-1 text-sm font-medium transition-colors ${retrieval === m ? "bg-card shadow-sm" : "text-muted-foreground hover:text-foreground"}`}>
                  {m === "vector" ? "Vector" : "Hybrid"}
                </button>
              ))}
            </div>
            <label className="mt-3 flex items-center justify-between text-sm">
              <span>Rerank<span className="block text-xs text-muted-foreground">Cross-encoder, more accurate but slower</span></span>
              <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} className="h-4 w-4 accent-[hsl(var(--primary))]" />
            </label>
          </div>
          <label className="block text-sm">
            <span className="flex justify-between text-xs font-medium text-muted-foreground"><span>Passages (top-k)</span><span className="tabular-nums text-foreground">{topK}</span></span>
            <input type="range" min={1} max={10} value={topK} onChange={(e) => setTopK(Number(e.target.value))}
                   className="mt-2 w-full accent-[hsl(var(--primary))]" />
          </label>
          <label className="flex items-center justify-between text-sm">
            <span>Debug mode<span className="block text-xs text-muted-foreground">Show prompt, tokens, latency</span></span>
            <input type="checkbox" checked={debug} onChange={(e) => setDebug(e.target.checked)} className="h-4 w-4 accent-[hsl(var(--primary))]" />
          </label>
        </Card>
      )}
    </div>
  );
}
