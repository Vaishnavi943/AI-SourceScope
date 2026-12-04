import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, ExternalLink, History, Layers, MessagesSquare, Network } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { AbstainCard } from "@/components/AbstainCard";
import { AgentTimeline } from "@/components/AgentTimeline";
import { AnswerView } from "@/components/AnswerView";
import { BottomSheet } from "@/components/BottomSheet";
import { ClarificationCard } from "@/components/ClarificationCard";
import { FeedbackButtons } from "@/components/FeedbackButtons";
import { GraphPanel } from "@/components/GraphPanel";
import { GroundingBadge } from "@/components/GroundingBadge";
import { LlmStatusBanner } from "@/components/LlmStatusBanner";
import { ModeToggle } from "@/components/ModeToggle";
import { PassagesPanel } from "@/components/PassagesPanel";
import { RunReplayDrawer } from "@/components/RunReplayDrawer";
import { SettingsPopover } from "@/components/SettingsPopover";
import { ThreadSidebar } from "@/components/ThreadSidebar";
import { useAgentStream } from "@/hooks/useAgentStream";
import { useHotkeyFocus } from "@/hooks/useHotkeyFocus";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { getThread, getThreads, type ChatMessage, type RunSummary } from "@/lib/api";
import { useSettings } from "@/store/useSettings";

const EXAMPLES = [
  "How do I allow cross-origin requests and add a custom middleware?", // multi-part: splits into sub-queries
  "how do I set it up?",                                               // ambiguous: the agent asks you
  "How do I deploy to AWS Lambda?",                                    // not in the docs: rewrites, then abstains
];

const newThreadId = () => (crypto.randomUUID ? crypto.randomUUID().replace(/-/g, "") : `t${Date.now()}${Math.random().toString(16).slice(2)}`);
const noop = () => {};

/** Earlier turns of the selected conversation (read from the checkpointer). Answers keep their text; passages live in the replay. */
function PastTurns({ messages, runs, onReplay }: { messages: ChatMessage[]; runs: RunSummary[]; onReplay: (runId: string) => void }) {
  const assistantTotal = messages.filter((m) => m.role === "assistant").length;
  const aligned = runs.length === assistantTotal;       // only offer replay when turns and runs line up one-to-one
  let turn = -1;
  return (
    <div className="space-y-3">
      {messages.map((m, i) => {
        if (m.role === "user") return <div key={i} className="ml-auto w-fit max-w-[90%] rounded-2xl rounded-tr-sm bg-primary/80 px-4 py-2.5 text-sm text-primary-foreground">{m.content}</div>;
        turn += 1;
        const run = aligned ? runs[runs.length - 1 - turn] : undefined;
        return (
          <Card key={i} className="p-4">
            <AnswerView answer={m.content} passages={[]} activeN={null} onCite={noop} />
            {run && <button type="button" onClick={() => onReplay(run.run_id)} className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"><History className="h-3.5 w-3.5" />Replay this run</button>}
          </Card>
        );
      })}
    </div>
  );
}

export default function AgenticAsk() {
  const { strategy, topK, retrieval, rerank } = useSettings();
  const a = useAgentStream();
  const qc = useQueryClient();
  const isDesktop = useMediaQuery("(min-width: 1024px)");
  const [activeThread, setActiveThread] = useState<string | undefined>();
  const [input, setInput] = useState("");
  const [activeN, setActiveN] = useState<number | null>(null);
  const [passagesOpen, setPassagesOpen] = useState(false);
  const [chatsOpen, setChatsOpen] = useState(false);
  const [showGraph, setShowGraph] = useState(false);
  const [replayRun, setReplayRun] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  useHotkeyFocus(inputRef);

  const threads = useQuery({ queryKey: ["threads"], queryFn: getThreads, retry: false });
  const thread = useQuery({ queryKey: ["thread", activeThread], queryFn: () => getThread(activeThread!), enabled: !!activeThread, retry: false });

  const final = a.final;
  const busy = a.status === "running";
  const paused = a.status === "paused";
  const started = a.status !== "idle";
  const cited = useMemo(() => new Set(final?.citations.map((c) => c.n) ?? []), [final]);

  // When a turn finishes, refresh the conversation list and the saved history.
  useEffect(() => {
    if (a.status !== "done" || !a.threadId) return;
    qc.invalidateQueries({ queryKey: ["threads"] });
    qc.invalidateQueries({ queryKey: ["thread", a.threadId] });
  }, [a.status, a.threadId, qc]);

  // The turn on screen is also in the saved history once it finishes: hide the saved copy so it is not shown twice.
  const saved = thread.data?.messages ?? [];
  const duplicated = final && saved.length >= 2 && saved[saved.length - 1].content === final.answer;
  const past = duplicated ? saved.slice(0, -2) : saved;
  const pastRuns = duplicated ? (thread.data?.runs ?? []).slice(1) : (thread.data?.runs ?? []);

  const submit = (e?: FormEvent, text = input) => {
    e?.preventDefault();
    const q = text.trim();
    if (!q || busy || paused) return;
    const tid = activeThread ?? newThreadId();
    setActiveThread(tid); setActiveN(null); setPassagesOpen(false); setShowGraph(false); setInput("");
    a.ask(q, { threadId: tid, strategy, k: topK, retrieval, rerank });
  };
  const selectThread = (id: string) => { a.reset(); setActiveThread(id); setChatsOpen(false); };
  const newChat = () => { a.reset(); setActiveThread(undefined); setChatsOpen(false); setInput(""); };

  const onCite = (n: number) => { setActiveN(n); if (!isDesktop) setPassagesOpen(true); };
  useEffect(() => {
    if (activeN == null) return;
    const t = setTimeout(() => document.getElementById(`passage-${activeN}`)?.scrollIntoView({ behavior: "smooth", block: "center" }), 50);
    return () => clearTimeout(t);
  }, [activeN, passagesOpen]);

  const order = final ? final.trace.map((t) => t.node) : a.steps.map((s) => s.node);
  const offTopic = final?.abstained && final.abstain_reason === "off_topic";
  const abstained = final?.abstained && !offTopic;
  const rewrote = final && final.search_query && final.search_query !== a.question;
  const panelTitle = final?.abstained ? "Closest passages (not used for an answer)" : "Passages used";
  const panel = <PassagesPanel passages={final?.passages ?? []} dropped={final?.dropped} activeN={activeN} cited={cited}
                               title={panelTitle} topScore={final?.top_score ?? null} threshold={null} />;
  const sidebar = <ThreadSidebar threads={threads.data?.threads ?? []} activeId={activeThread} loading={threads.isPending} onSelect={selectThread} onNew={newChat} />;

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 pb-24 lg:pb-6">
      <div className="grid gap-6 lg:grid-cols-[220px_minmax(0,1fr)_380px]">
        {isDesktop && <aside className="lg:sticky lg:top-20 lg:max-h-[calc(100vh-6.5rem)] lg:self-start lg:overflow-y-auto">{sidebar}</aside>}

        <section className="min-w-0">
          <div className="mb-3 flex items-center justify-between gap-2">
            <ModeToggle />
            {!isDesktop && <Button variant="outline" size="sm" onClick={() => setChatsOpen(true)}><MessagesSquare className="h-4 w-4" />Chats</Button>}
          </div>
          <LlmStatusBanner />
          <form onSubmit={submit} className="flex gap-2">
            <Input ref={inputRef} value={input} onChange={(e) => setInput(e.target.value)} className="h-11" disabled={paused}
                   placeholder={paused ? "Answer the question below to continue" : "Ask about the FastAPI docs...  (Ctrl/Cmd+K)"} aria-label="Your question" />
            <Button type="submit" className="h-11 w-11 px-0" disabled={!input.trim() || busy || paused} aria-label="Ask"><ArrowUp className="h-4 w-4" /></Button>
            <SettingsPopover />
          </form>
          <p className="mt-2 text-xs text-muted-foreground">
            Agentic · chunking {strategy} · top-{topK} · {retrieval}{rerank ? " + rerank" : ""}{activeThread ? " · this chat remembers earlier questions" : ""}
          </p>

          <div className="mt-6 space-y-5">
            {past.length > 0 && <PastTurns messages={past} runs={pastRuns} onReplay={setReplayRun} />}

            {!started && past.length === 0 && (
              <Card className="p-6">
                <p className="font-medium">An assistant that checks its own work.</p>
                <p className="mt-1 text-sm text-muted-foreground">It routes your question, grades what it finds, rewrites weak searches, verifies the answer against the passages, and remembers this conversation. Watch each step as it happens.</p>
                <div className="mt-4 flex flex-wrap gap-2">
                  {EXAMPLES.map((q) => <button key={q} type="button" className="rounded-full border px-3 py-1.5 text-xs hover:bg-muted" onClick={() => submit(undefined, q)}>{q}</button>)}
                </div>
              </Card>
            )}

            {started && <div className="ml-auto w-fit max-w-[90%] rounded-2xl rounded-tr-sm bg-primary px-4 py-2.5 text-sm text-primary-foreground">{a.question}</div>}

            {final && (
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                {final.route && <span className="rounded-full bg-muted px-2 py-0.5">route: {final.route.replace("_", " ")}</span>}
                {final.clarified_with && <span className="rounded-full bg-muted px-2 py-0.5">you chose: {final.clarified_with}</span>}
                {rewrote && final.sub_queries.length === 0 && <span>Searched as: <span className="text-foreground">“{final.search_query}”</span></span>}
                {final.sub_queries.length > 0 && <span>Searched as {final.sub_queries.length} queries: <span className="text-foreground">{final.sub_queries.map((q) => `“${q}”`).join(" · ")}</span></span>}
              </div>
            )}

            {a.steps.length > 0 && <AgentTimeline steps={a.steps} />}
            {paused && a.clarification && <ClarificationCard clarification={a.clarification} onChoose={(c) => a.resume(c)} />}

            {a.status === "error" && (
              <Card className="border-red-500/40 p-4 text-sm"><p className="font-medium">Something went wrong</p><p className="mt-1 text-muted-foreground">{a.error}</p></Card>
            )}

            {abstained && <AbstainCard reason={final!.abstain_reason} retries={final!.retries} />}
            {offTopic && <Card className="p-5 text-sm"><p className="mb-1 text-xs font-medium text-muted-foreground">Outside the documentation</p>{final!.answer}</Card>}

            {!abstained && !offTopic && a.answer && (
              <Card className="space-y-4 p-5">
                <AnswerView answer={a.answer} passages={final?.passages ?? []} activeN={activeN} onCite={onCite} streaming={busy}
                            unsupported={final && final.grounded === false ? final.unsupported_sentences : []} />
                {final && <GroundingBadge final={final} />}
                {final && final.citations.length > 0 && (
                  <div className="border-t pt-3">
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
                  <p className="text-xs text-amber-600 dark:text-amber-400">Warning: the answer cited passage numbers that do not exist ({final.invalid_citations.map((n) => `[${n}]`).join(", ")}).</p>
                )}
              </Card>
            )}

            {(busy || final) && a.steps.length > 0 && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  {final ? <FeedbackButtons key={final.query_id} queryId={final.query_id} /> : <span />}
                  <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                    {final && <span>{final.retries} rewrite{final.retries === 1 ? "" : "s"} · {final.regenerations} regeneration{final.regenerations === 1 ? "" : "s"} · {final.usage.input_tokens + final.usage.output_tokens} tokens{final.timings.total_ms != null && ` · ${Math.round(final.timings.total_ms)} ms`}</span>}
                    <Button variant="outline" size="sm" onClick={() => setShowGraph((v) => !v)} aria-pressed={showGraph}><Network className="h-3.5 w-3.5" />{showGraph ? "Hide graph" : "Show graph"}</Button>
                    {final?.run_id && <Button variant="outline" size="sm" onClick={() => setReplayRun(final.run_id)}><History className="h-3.5 w-3.5" />Replay</Button>}
                  </div>
                </div>
                {showGraph && <GraphPanel order={order} finished={a.status === "done"} />}
              </div>
            )}
          </div>
        </section>

        {isDesktop && <aside className="lg:sticky lg:top-20 lg:self-start"><div className="max-h-[calc(100vh-6.5rem)] overflow-y-auto pr-1">{panel}</div></aside>}
      </div>

      {!isDesktop && final && (final.passages.length > 0) && (
        <div className="fixed inset-x-0 bottom-0 z-20 border-t bg-background/90 p-3 backdrop-blur">
          <Button className="w-full" variant="outline" onClick={() => setPassagesOpen(true)}><Layers className="h-4 w-4" />Passages ({final.passages.length}{final.dropped.length ? ` + ${final.dropped.length} dropped` : ""})</Button>
        </div>
      )}
      {!isDesktop && <BottomSheet open={passagesOpen} onClose={() => setPassagesOpen(false)} title={panelTitle}>{panel}</BottomSheet>}
      {!isDesktop && <BottomSheet open={chatsOpen} onClose={() => setChatsOpen(false)} title="Conversations">{sidebar}</BottomSheet>}
      {replayRun && <RunReplayDrawer key={replayRun} runId={replayRun} onClose={() => setReplayRun(null)} />}
    </div>
  );
}
