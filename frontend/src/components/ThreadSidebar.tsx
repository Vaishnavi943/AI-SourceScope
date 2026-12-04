import { MessageSquare, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { ThreadInfo } from "@/lib/api";
import { cn } from "@/lib/utils";

export function ThreadSidebar({ threads, activeId, loading, onSelect, onNew }:
  { threads: ThreadInfo[]; activeId?: string; loading?: boolean; onSelect: (id: string) => void; onNew: () => void }) {
  return (
    <nav aria-label="Conversations" className="space-y-2">
      <Button variant="outline" className="w-full" onClick={onNew}><Plus className="h-4 w-4" />New chat</Button>
      {loading && Array.from({ length: 3 }).map((_, i) => <div key={i} className="h-12 animate-pulse rounded-xl bg-muted" />)}
      {!loading && threads.length === 0 && <p className="px-1 text-xs text-muted-foreground">No conversations yet. Ask something in Agentic mode.</p>}
      <ul className="space-y-1">
        {threads.map((t) => (
          <li key={t.id}>
            <button type="button" onClick={() => onSelect(t.id)} aria-current={t.id === activeId}
              className={cn("flex w-full items-start gap-2 rounded-xl px-3 py-2 text-left text-sm hover:bg-muted", t.id === activeId && "bg-muted")}>
              <MessageSquare className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
              <span className="min-w-0">
                <span className="block truncate">{t.title}</span>
                <span className="block text-xs text-muted-foreground">{t.n_turns} turn{t.n_turns === 1 ? "" : "s"} · {new Date(t.updated_at).toLocaleDateString()}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}
