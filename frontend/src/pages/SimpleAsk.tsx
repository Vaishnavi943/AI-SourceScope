import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { ArrowUp, Bug, ExternalLink, Layers } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { AbstainCard } from "@/components/AbstainCard";
import { AnswerView } from "@/components/AnswerView";
import { BottomSheet } from "@/components/BottomSheet";
import { DebugDrawer } from "@/components/DebugDrawer";
import { FeedbackButtons } from "@/components/FeedbackButtons";
import { PassagesPanel } from "@/components/PassagesPanel";
import { LlmStatusBanner } from "@/components/LlmStatusBanner";
import { ModeToggle } from "@/components/ModeToggle";
import { SettingsPopover } from "@/components/SettingsPopover";
import { useAskStream } from "@/hooks/useAskStream";
import { useHotkeyFocus } from "@/hooks/useHotkeyFocus";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { useSettings } from "@/store/useSettings";

const EXAMPLES = [
  "How do I allow cross-origin requests?",
  "How do I run a task after returning a response?",
  "How do I limit a query parameter to 50 characters?",
  "How do I deploy to AWS Lambda?", // not in the docs: should abstain
];

export default function SimpleAsk() {
  const { strategy, topK, debug, retrieval, rerank } = useSettings();
  const s = useAskStream();
  const [input, setInput] = useState("");
  const [activeN, setActiveN] = useState<number | null>(null);   // which passage is highlighted
  const [sheetOpen, setSheetOpen] = useState(false);              // mobile passages sheet
  const [debugOpen, setDebugOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const isDesktop = useMediaQuery("(min-width: 1024px)");
  useHotkeyFocus(inputRef);

  const final = s.final;
  const busy = s.status === "retrieving" || s.status === "streaming";
  const abstained = final ? final.abstained : s.willAbstain && s.status !== "retrieving";
  const reason = final?.abstain_reason ?? (s.willAbstain ? "low_score" : null);
  const cited = useMemo(() => new Set(final?.citations.map((c) => c.n) ?? []), [final]);

  const submit = (e?: FormEvent, text = input) => {
    e?.preventDefault();
    const q = text.trim();
    if (!q || busy) return;
    setActiveN(null); setSheetOpen(false); setDebugOpen(false);
    s.ask(q, strategy, topK, retrieval, rerank);
  };

  const onCite = (n: number) => { setActiveN(n); if (!isDesktop) setSheetOpen(true); };
  // After a click, scroll the matching passage into view (inside the side panel or the sheet).
  useEffect(() => {
    if (activeN == null) return;
    const t = setTimeout(() => document.getElementById(`passage-${activeN}`)?.scrollIntoView({ behavior: "smooth", block: "center" }), 50);
    return () => clearTimeout(t);
  }, [activeN, sheetOpen]);

  const panelTitle = abstained ? "Closest passages (not used for an answer)" : "Retrieved passages";
  const panel = (
    <PassagesPanel passages={s.passages} activeN={activeN} cited={cited} title={panelTitle}
                   topScore={s.topScore} threshold={s.threshold} loading={s.status === "retrieving"} />
  );

  return (
    <div className="mx-auto max-w-6xl px-4 py-6 pb-24 lg:pb-6">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_420px]">
        <section className="min-w-0">
          <div className="mb-3"><ModeToggle /></div>
          <LlmStatusBanner />
          <form onSubmit={submit} className="flex gap-2">
            <Input ref={inputRef} value={input} onChange={(e) => setInput(e.target.value)} className="h-11"
                   placeholder="Ask about the FastAPI docs...  (Ctrl/Cmd+K)" aria-label="Your question" />
            <Button type="submit" className="h-11 w-11 px-0" disabled={!input.trim() || busy} aria-label="Ask"><ArrowUp className="h-4 w-4" /></Button>
            <SettingsPopover />
          </form>
          <p className="mt-2 text-xs text-muted-foreground">Chunking {strategy} · top-{topK} passages · {retrieval}{rerank ? " + rerank" : ""}</p>

          <div className="mt-6 space-y-5" aria-live="polite">
            {s.status === "idle" && (
              <Card className="p-6">
                <p className="font-medium">Ask a question, then check the evidence.</p>
                <p className="mt-1 text-sm text-muted-foreground">Every answer shows the passages it was built from. Click a citation to jump to its passage.</p>
                <div className="mt-4 flex flex-wrap gap-2">
                  {EXAMPLES.map((q) => (
                    <button key={q} type="button" className="rounded-full border px-3 py-1.5 text-xs hover:bg-muted"
                            onClick={() => { setInput(q); submit(undefined, q); }}>{q}</button>
                  ))}
                </div>
              </Card>
            )}

            {s.status !== "idle" && (
              <div className="ml-auto w-fit max-w-[90%] rounded-2xl rounded-tr-sm bg-primary px-4 py-2.5 text-sm text-primary-foreground">{s.question}</div>
            )}

            {s.status === "retrieving" && (
              <Card className="animate-pulse space-y-3 p-5"><div className="h-3 w-full rounded bg-muted" /><div className="h-3 w-11/12 rounded bg-muted" /><div className="h-3 w-2/3 rounded bg-muted" /></Card>
            )}

            {s.status === "error" && (
              <Card className="border-red-500/40 p-4 text-sm"><p className="font-medium">Something went wrong</p><p className="mt-1 text-muted-foreground">{s.error}</p>
                {s.passages.length > 0 && <p className="mt-2 text-muted-foreground">Retrieval worked, so the passages are still listed.</p>}</Card>
            )}

            {abstained && <AbstainCard reason={reason} topScore={final?.top_score ?? s.topScore} threshold={final?.threshold ?? s.threshold} />}

            {!abstained && s.answer && (
              <Card className="p-5">
                <AnswerView answer={final?.answer ?? s.answer} passages={s.passages} activeN={activeN} onCite={onCite} streaming={s.status === "streaming"} />
                {final && final.citations.length > 0 && (
                  <div className="mt-4 border-t pt-3">
                    <p className="mb-2 text-xs font-medium text-muted-foreground">Sources</p>
                    <ul className="space-y-1 text-sm">
                      {final.citations.map((c) => (
                        <li key={c.n} className="flex items-center gap-2">
                          <button type="button" onClick={() => onCite(c.n)} className="rounded bg-primary/10 px-1.5 text-xs font-semibold text-primary">{c.n}</button>
                          <a href={c.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:text-primary">{c.title}<ExternalLink className="h-3 w-3" aria-hidden /></a>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {final && final.invalid_citations.length > 0 && (
                  <p className="mt-3 text-xs text-amber-600 dark:text-amber-400">
                    Warning: the answer cited passage numbers that do not exist ({final.invalid_citations.map((n) => `[${n}]`).join(", ")}). Treat it with care.
                  </p>
                )}
              </Card>
            )}

            {final && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                <FeedbackButtons key={final.query_id} queryId={final.query_id} />
                <div className="flex items-center gap-3 text-xs text-muted-foreground">
                  <span>{final.timings.total_ms != null && `${Math.round(final.timings.total_ms)} ms`}</span>
                  {debug && <Button variant="outline" size="sm" onClick={() => setDebugOpen(true)}><Bug className="h-3.5 w-3.5" />Debug</Button>}
                </div>
              </div>
            )}
          </div>
        </section>

        {isDesktop && (
          <aside className="lg:sticky lg:top-20 lg:self-start">
            <div className="max-h-[calc(100vh-6.5rem)] overflow-y-auto pr-1">{panel}</div>
          </aside>
        )}
      </div>

      {!isDesktop && s.passages.length > 0 && (
        <div className="fixed inset-x-0 bottom-0 z-20 border-t bg-background/90 p-3 backdrop-blur">
          <Button className="w-full" variant="outline" onClick={() => setSheetOpen(true)}>
            <Layers className="h-4 w-4" />Retrieved passages ({s.passages.length})
          </Button>
        </div>
      )}
      {!isDesktop && <BottomSheet open={sheetOpen} onClose={() => setSheetOpen(false)} title={panelTitle}>{panel}</BottomSheet>}
      <DebugDrawer open={debugOpen} onClose={() => setDebugOpen(false)} final={final} />
    </div>
  );
}
