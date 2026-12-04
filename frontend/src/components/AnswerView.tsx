import { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import { CitationChip } from "@/components/CitationChip";
import type { SearchResult } from "@/lib/api";
import { underlinePlugin } from "@/lib/underline";

/** Turn "[1]" / "[1, 3]" into markdown links "#cite-1" so we can render chips,
 *  but only for passage numbers that exist, and never inside code. */
export function linkCitations(text: string, maxN: number): string {
  return text
    .split(/(```[\s\S]*?```|`[^`\n]*`)/g) // odd indexes are code segments: leave untouched
    .map((part, i) =>
      i % 2 === 1 ? part : part.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (match, group: string) => {
        const nums = group.split(/\s*,\s*/).map(Number);
        return nums.some((n) => n < 1 || n > maxN) ? match : nums.map((n) => `[${n}](#cite-${n})`).join("");
      }))
    .join("");
}

export function AnswerView({ answer, passages, activeN, onCite, streaming, unsupported = [] }:
  { answer: string; passages: SearchResult[]; activeN: number | null; onCite: (n: number) => void; streaming?: boolean; unsupported?: string[] }) {
  // Sentences the grounding check flagged get a wavy underline (best-effort text match).
  const plugins = useMemo(() => (unsupported.length ? [underlinePlugin(unsupported)] : []), [unsupported]);
  return (
    <div className="md-answer">
      <ReactMarkdown
        remarkPlugins={plugins}
        components={{
          a: ({ href, children }) => {
            const m = href?.match(/^#cite-(\d+)$/);
            if (!m) return <a href={href} target="_blank" rel="noreferrer" className="text-primary underline">{children}</a>;
            const n = Number(m[1]);
            return <CitationChip n={n} title={passages[n - 1]?.title} active={activeN === n} onClick={onCite} />;
          },
        }}
      >
        {linkCitations(answer, passages.length)}
      </ReactMarkdown>
      {streaming && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-primary align-middle" aria-hidden />}
    </div>
  );
}
