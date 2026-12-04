import { CircleHelp } from "lucide-react";
import { Card } from "@/components/ui/card";

/** Shown instead of an answer when the evidence isn't there. Never a made-up answer. */
export function AbstainCard({ reason, topScore, threshold, retries }:
  { reason: string | null; topScore?: number | null; threshold?: number | null; retries?: number }) {
  return (
    <Card className="border-amber-500/40 bg-amber-500/10 p-5">
      <div className="flex items-start gap-3">
        <CircleHelp className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
        <div>
          <p className="font-semibold">I couldn't find enough information in the documents to answer this.</p>
          <p className="mt-1 text-sm text-muted-foreground">
            {reason === "low_score" && topScore != null && threshold != null
              ? `The closest passage scored ${topScore.toFixed(2)}, below the ${threshold.toFixed(2)} cut-off, so no answer was generated.`
              : reason === "no_relevant_passages"
                ? `After ${retries ?? 0} query rewrite${retries === 1 ? "" : "s"}, none of the retrieved passages were relevant to the question, so no answer was generated.`
                : "The passages that were retrieved did not contain the answer, so the model declined to guess."}
            {" "}The closest passages are still listed so you can see what was found.
          </p>
        </div>
      </div>
    </Card>
  );
}
