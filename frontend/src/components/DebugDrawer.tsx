import { useEffect, useState } from "react";
import { Copy, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { AskFinal } from "@/lib/api";

const STAGES: [string, string][] = [
  ["embed_ms", "Embed question"], ["search_ms", "Vector search"], ["bm25_ms", "BM25 keyword search"], ["rerank_ms", "Cross-encoder rerank"], ["first_token_ms", "Time to first token"],
  ["generate_ms", "Generation"], ["total_ms", "Total"],
];

function Block({ title, text }: { title: string; text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <section>
      <div className="mb-1 flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{title}</h3>
        <Button variant="ghost" size="sm" onClick={() => { navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1200); }}>
          <Copy className="h-3.5 w-3.5" />{copied ? "Copied" : "Copy"}
        </Button>
      </div>
      <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-muted p-3 text-xs">{text}</pre>
    </section>
  );
}

/** Everything the model saw and how long each stage took: this is how you tell a retrieval failure from a generation failure. */
export function DebugDrawer({ open, onClose, final }: { open: boolean; onClose: () => void; final: AskFinal | null }) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  if (!open || !final) return null;
  const fmt = (v: number | null | undefined) => (v == null ? "-" : `${v} ms`);
  return (
    <div className="fixed inset-0 z-40" role="dialog" aria-modal="true" aria-label="Debug details">
      <div className="absolute inset-0 bg-black/40" onClick={onClose} />
      <aside className="absolute right-0 top-0 h-full w-full space-y-5 overflow-y-auto border-l bg-background p-4 shadow-xl sm:w-[540px]">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold">Debug details</h2>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close"><X className="h-4 w-4" /></Button>
        </div>
        <section className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
          <span className="text-muted-foreground">Query id</span><span>{final.query_id}</span>
          <span className="text-muted-foreground">Strategy / top-k</span><span>{final.strategy} / {final.k}</span>
          <span className="text-muted-foreground">Retrieval</span><span>{final.retrieval ?? "vector"}{final.rerank ? " + rerank" : ""}</span>
          <span className="text-muted-foreground">Top score vs cut-off</span><span>{final.top_score.toFixed(3)} vs {final.threshold.toFixed(2)}</span>
          <span className="text-muted-foreground">Abstained</span><span>{final.abstained ? `yes (${final.abstain_reason})` : "no"}</span>
          <span className="text-muted-foreground">Model</span><span>{final.model ?? "not called"}</span>
          <span className="text-muted-foreground">Tokens in / out</span>
          <span>{final.usage ? `${final.usage.input_tokens ?? "-"} / ${final.usage.output_tokens ?? "-"}` : "-"}</span>
        </section>
        <section>
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">Latency per stage</h3>
          <div className="space-y-1 text-sm">
            {STAGES.filter(([key]) => final.timings[key] != null || !["bm25_ms", "rerank_ms"].includes(key)).map(([key, label]) => (
              <div key={key} className="flex justify-between"><span>{label}</span><span className="tabular-nums">{fmt(final.timings[key])}</span></div>
            ))}
          </div>
        </section>
        {final.prompt ? (
          <>
            <Block title="System prompt" text={final.prompt.system} />
            <Block title="User message (passages + question)" text={final.prompt.user} />
          </>
        ) : (
          <p className="rounded-lg bg-muted p-3 text-sm">The language model was not called: the score check abstained first.</p>
        )}
      </aside>
    </div>
  );
}
