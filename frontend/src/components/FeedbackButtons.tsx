import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { ThumbsDown, ThumbsUp } from "lucide-react";
import { Button } from "@/components/ui/button";
import { postFeedback, type FeedbackTag } from "@/lib/api";
import { cn } from "@/lib/utils";

const TAGS: { value: FeedbackTag; label: string }[] = [
  { value: "wrong_passage", label: "Wrong passage retrieved" },
  { value: "misread_passage", label: "Passage misread" },
  { value: "other", label: "Other" },
];

/** 👍 sends immediately. 👎 asks WHY first: that tag feeds the failure analysis (retrieval vs generation). */
export function FeedbackButtons({ queryId }: { queryId: number }) {
  const [phase, setPhase] = useState<"idle" | "tagging" | "sent">("idle");
  const [tag, setTag] = useState<FeedbackTag | undefined>();
  const mut = useMutation({ mutationFn: postFeedback, onSuccess: () => setPhase("sent") });

  if (phase === "sent") return <p className="text-xs text-muted-foreground">Thanks, feedback saved.</p>;
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-1">
        <span className="mr-1 text-xs text-muted-foreground">Was this helpful?</span>
        <Button variant="ghost" size="icon" aria-label="Helpful" disabled={mut.isPending}
                onClick={() => mut.mutate({ query_id: queryId, rating: "up" })}><ThumbsUp className="h-4 w-4" /></Button>
        <Button variant="ghost" size="icon" aria-label="Not helpful" onClick={() => setPhase("tagging")}><ThumbsDown className="h-4 w-4" /></Button>
      </div>
      {phase === "tagging" && (
        <div className="flex flex-wrap items-center gap-2">
          {TAGS.map((t) => (
            <button key={t.value} type="button" onClick={() => setTag(t.value)}
              className={cn("rounded-full border px-3 py-1 text-xs", tag === t.value ? "border-primary bg-primary/10 text-primary" : "hover:bg-muted")}>
              {t.label}
            </button>
          ))}
          <Button size="sm" disabled={mut.isPending} onClick={() => mut.mutate({ query_id: queryId, rating: "down", tag })}>Send</Button>
        </div>
      )}
      {mut.isError && <p className="text-xs text-red-500">Could not save: {(mut.error as Error).message}</p>}
    </div>
  );
}
