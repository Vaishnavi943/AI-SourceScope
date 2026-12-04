import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronDown, ExternalLink } from "lucide-react";
import { Card } from "@/components/ui/card";
import { StrategyToggle } from "@/components/StrategyToggle";
import { getDocumentChunks, getDocuments, type DocumentInfo } from "@/lib/api";
import { useSettings } from "@/store/useSettings";
import { cn } from "@/lib/utils";

function ChunkPreview({ docId }: { docId: string }) {
  const strategy = useSettings((s) => s.strategy);
  const [all, setAll] = useState(false);
  const { data, isPending, error } = useQuery({ queryKey: ["chunks", docId, strategy], queryFn: () => getDocumentChunks(docId, strategy), retry: false });
  if (isPending) return <p className="p-4 text-sm text-muted-foreground">Loading chunks...</p>;
  if (error) return <p className="p-4 text-sm text-red-500">{(error as Error).message}</p>;
  const shown = all ? data.chunks : data.chunks.slice(0, 6);
  return (
    <div className="space-y-2 border-t p-4">
      {shown.map((c) => (
        <div key={c.chunk_id} className="rounded-lg bg-muted p-3">
          <p className="mb-1 text-xs text-muted-foreground">#{c.chunk_index} · {c.section_path} · {c.text.length} chars</p>
          <p className="whitespace-pre-wrap break-words text-xs leading-relaxed">{c.text}</p>
        </div>
      ))}
      {data.count > 6 && (
        <button type="button" className="text-xs font-medium text-primary hover:underline" onClick={() => setAll((v) => !v)}>
          {all ? "Show fewer" : `Show all ${data.count} chunks`}
        </button>
      )}
    </div>
  );
}

function DocRow({ doc }: { doc: DocumentInfo }) {
  const [open, setOpen] = useState(false);
  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="min-w-0">
          <a href={doc.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-medium hover:text-primary">
            {doc.title}<ExternalLink className="h-3.5 w-3.5" aria-hidden />
          </a>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {doc.n_chars.toLocaleString()} chars · {doc.n_headings} headings · chunks: A {doc.chunks.A} / B {doc.chunks.B}
          </p>
        </div>
        <button type="button" onClick={() => setOpen((v) => !v)} aria-expanded={open}
                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs hover:bg-muted">
          Preview chunks<ChevronDown className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-180")} />
        </button>
      </div>
      {open && <ChunkPreview docId={doc.doc_id} />}
    </Card>
  );
}

export default function Library() {
  const { strategy, setStrategy } = useSettings();
  const { data, isPending, error } = useQuery({ queryKey: ["documents"], queryFn: getDocuments, retry: false });
  const totals = data?.documents.reduce((t, d) => ({ A: t.A + d.chunks.A, B: t.B + d.chunks.B }), { A: 0, B: 0 });
  return (
    <div className="mx-auto max-w-3xl px-4 py-8">
      <h1 className="text-2xl font-semibold tracking-tight">Document library</h1>
      <p className="mt-1 text-sm text-muted-foreground">The 20 pages the assistant can use, and how each chunking strategy cut them up.</p>
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <StrategyToggle value={strategy} onChange={setStrategy} />
        {totals && <p className="text-xs text-muted-foreground">{data!.count} docs · {totals.A.toLocaleString()} chunks (A) · {totals.B.toLocaleString()} chunks (B)</p>}
      </div>
      <div className="mt-5 space-y-3">
        {isPending && Array.from({ length: 5 }).map((_, i) => <Card key={i} className="h-16 animate-pulse" />)}
        {error && <Card className="p-4 text-sm text-red-500">{(error as Error).message}</Card>}
        {data?.documents.map((d) => <DocRow key={d.doc_id} doc={d} />)}
      </div>
    </div>
  );
}
