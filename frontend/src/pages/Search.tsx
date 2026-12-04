import { useRef, useState, type FormEvent } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Search as SearchIcon, AlertCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card } from "@/components/ui/card";
import { SourceCard } from "@/components/SourceCard";
import { StrategyToggle } from "@/components/StrategyToggle";
import { search } from "@/lib/api";
import { useHotkeyFocus } from "@/hooks/useHotkeyFocus";
import { useSettings } from "@/store/useSettings";

const EXAMPLES = [
  "How do I declare a query parameter?",
  "How do I allow cross-origin requests?",
  "How do I run a task after returning a response?",
];

export default function Search() {
  const { strategy, topK, retrieval, rerank, setStrategy, setTopK } = useSettings();
  const [input, setInput] = useState("");     // what the user is typing
  const [query, setQuery] = useState("");     // what was actually submitted
  const inputRef = useRef<HTMLInputElement>(null);

  useHotkeyFocus(inputRef); // Ctrl/Cmd+K focuses the search box

  // useQuery (TanStack Query): fetches, caches and tracks loading/error state for us.
  // The key includes strategy and k, so changing them automatically re-runs the search.
  const { data, isFetching, isPending, error } = useQuery({
    queryKey: ["search", query, strategy, topK, retrieval, rerank],
    queryFn: () => search({ query, strategy, k: topK, retrieval, rerank }),
    enabled: query.length > 0,
    placeholderData: keepPreviousData,
    retry: false,
  });

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (input.trim()) setQuery(input.trim());
  };
  const runExample = (q: string) => { setInput(q); setQuery(q); };

  return (
    <div className="mx-auto max-w-3xl px-4 py-8">
      <h1 className="text-2xl font-semibold tracking-tight">Semantic search</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Retrieval only, no LLM. See which passages the index finds and how well they score.
      </p>

      <form onSubmit={submit} className="mt-6 flex gap-2">
        <div className="relative flex-1">
          <SearchIcon className="pointer-events-none absolute left-3.5 top-3.5 h-4 w-4 text-muted-foreground" aria-hidden />
          <Input ref={inputRef} value={input} onChange={(e) => setInput(e.target.value)}
                 placeholder="Ask about the docs...  (Ctrl/Cmd+K)" className="pl-10" aria-label="Search query" />
        </div>
        <Button type="submit" className="h-11" disabled={!input.trim()}>Search</Button>
      </form>

      <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-3">
        <StrategyToggle value={strategy} onChange={setStrategy} />
        <label className="flex items-center gap-3 text-sm">
          <span className="text-muted-foreground">Top-k</span>
          <input type="range" min={1} max={20} value={topK} onChange={(e) => setTopK(Number(e.target.value))}
                 className="w-32 accent-[hsl(var(--primary))]" aria-label="Number of results" />
          <span className="w-5 tabular-nums">{topK}</span>
        </label>
      </div>

      <div className="mt-6 space-y-3" aria-live="polite">
        {error && (
          <Card className="flex items-start gap-3 border-red-500/40 p-4 text-sm">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" aria-hidden />
            <div><p className="font-medium">Search failed</p><p className="text-muted-foreground">{(error as Error).message}</p></div>
          </Card>
        )}

        {query && isPending && !error &&
          Array.from({ length: 3 }).map((_, i) => (
            <Card key={i} className="animate-pulse space-y-3 p-4">
              <div className="h-4 w-1/3 rounded bg-muted" />
              <div className="h-3 w-full rounded bg-muted" />
              <div className="h-3 w-5/6 rounded bg-muted" />
            </Card>
          ))}

        {data && !error && (
          <>
            <p className="text-xs text-muted-foreground">
              {data.results.length} results · {data.retrieval}{data.rerank ? " + rerank" : ""} · top score {data.top_score?.toFixed(2)} · {Math.round(data.timings.total_ms ?? data.timings.embed_ms + data.timings.search_ms)} ms total
              {isFetching && " · updating..."}
            </p>
            {data.results.map((r) => <SourceCard key={r.chunk_id} result={r} />)}
          </>
        )}

        {!query && (
          <Card className="p-6 text-center">
            <p className="text-sm font-medium">Try a question</p>
            <div className="mt-3 flex flex-wrap justify-center gap-2">
              {EXAMPLES.map((q) => (
                <button key={q} type="button" onClick={() => runExample(q)}
                        className="rounded-full border px-3 py-1.5 text-xs hover:bg-muted">{q}</button>
              ))}
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
