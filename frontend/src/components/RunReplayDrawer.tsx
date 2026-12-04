import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { GraphPanel } from "@/components/GraphPanel";
import { getRunTrace } from "@/lib/api";
import { NODE_LABELS } from "@/lib/agentGraph";

/** Step through a saved run one node at a time. Everything comes from the checkpoint history (GET /runs/{id}/trace). */
export function RunReplayDrawer({ runId, onClose }: { runId: string; onClose: () => void }) {
  const { data, isPending, error } = useQuery({ queryKey: ["run-trace", runId], queryFn: () => getRunTrace(runId), retry: false });
  const [chosen, setChosen] = useState<number | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const steps = data?.steps ?? [];
  const index = Math.min(chosen ?? steps.length - 1, steps.length - 1);
  const step = steps[index];
  const order = steps.slice(0, index + 1).flatMap((s) => s.entries.map((e) => e.node));
  const last = index === steps.length - 1;

  return (
    <div className="fixed inset-0 z-40" role="dialog" aria-modal="true" aria-label="Run replay">
      <div className="absolute inset-0 bg-black/40" onClick={onClose} />
      <aside className="absolute right-0 top-0 h-full w-full space-y-4 overflow-y-auto border-l bg-background p-4 shadow-xl sm:w-[560px]">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold">Run replay</h2>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close"><X className="h-4 w-4" /></Button>
        </div>
        {isPending && <div className="h-40 animate-pulse rounded-xl bg-muted" />}
        {error && <p className="text-sm text-red-500">{(error as Error).message}</p>}
        {data && step && (
          <>
            <p className="text-sm text-muted-foreground">“{data.question}”</p>
            <div className="flex items-center gap-2">
              <Button variant="outline" size="icon" disabled={index <= 0} onClick={() => setChosen(index - 1)} aria-label="Previous step"><ChevronLeft className="h-4 w-4" /></Button>
              <input type="range" min={0} max={steps.length - 1} value={index} onChange={(e) => setChosen(Number(e.target.value))}
                     className="flex-1 accent-[hsl(var(--primary))]" aria-label="Replay position" />
              <Button variant="outline" size="icon" disabled={last} onClick={() => setChosen(index + 1)} aria-label="Next step"><ChevronRight className="h-4 w-4" /></Button>
              <span className="w-16 text-right text-xs tabular-nums text-muted-foreground">{index + 1} / {steps.length}</span>
            </div>
            <GraphPanel order={order} finished={last} height={360} />
            <section className="space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">This step</h3>
              {step.entries.map((e, i) => (
                <div key={i} className="rounded-xl border p-3 text-sm">
                  <div className="flex justify-between"><span className="font-medium">{NODE_LABELS[e.node] ?? e.node}</span><span className="text-xs tabular-nums text-muted-foreground">{Math.round(e.ms)} ms</span></div>
                  <p className="mt-1 break-words text-xs text-muted-foreground">{e.summary}</p>
                </div>
              ))}
            </section>
            <section>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">State after this step</h3>
              <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-sm">
                <dt className="text-muted-foreground">Route</dt><dd>{step.state.route || "-"}</dd>
                <dt className="text-muted-foreground">Search query</dt><dd className="break-words">{step.state.search_query || "-"}</dd>
                {step.state.sub_queries.length > 0 && (<><dt className="text-muted-foreground">Sub-queries</dt><dd className="break-words">{step.state.sub_queries.join(" | ")}</dd></>)}
                {step.state.clarified_with && (<><dt className="text-muted-foreground">You chose</dt><dd>{step.state.clarified_with}</dd></>)}
                <dt className="text-muted-foreground">Rewrites / regenerations</dt><dd>{step.state.retries} / {step.state.regenerations}</dd>
                <dt className="text-muted-foreground">Passages</dt><dd>{step.state.n_documents} retrieved · {step.state.n_graded} graded · {step.state.n_relevant} relevant</dd>
                <dt className="text-muted-foreground">Grounded</dt><dd>{step.state.grounded === null ? "not checked yet" : step.state.grounded ? "yes" : "no"}</dd>
                <dt className="text-muted-foreground">Answer so far</dt><dd className="whitespace-pre-wrap break-words">{step.state.answer || "-"}</dd>
              </dl>
            </section>
          </>
        )}
        {data && !step && <p className="text-sm text-muted-foreground">No saved steps for this run.</p>}
      </aside>
    </div>
  );
}
