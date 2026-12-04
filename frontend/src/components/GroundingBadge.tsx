import { ShieldAlert, ShieldCheck, ShieldOff } from "lucide-react";
import type { AgentFinal } from "@/lib/api";
import { cn } from "@/lib/utils";

/** Result of the grounding check: is every factual sentence supported by the passages? */
export function GroundingBadge({ final }: { final: Pick<AgentFinal, "grounded" | "grounding_verified" | "low_confidence" | "unsupported_sentences" | "regenerations"> }) {
  if (final.grounded === null) return null;
  let Icon = ShieldCheck, text = "Verified against sources", style = "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400";
  if (final.low_confidence) { Icon = ShieldAlert; text = "Low confidence"; style = "bg-amber-500/15 text-amber-700 dark:text-amber-400"; }
  else if (!final.grounding_verified) { Icon = ShieldOff; text = "Not verified (checker unavailable)"; style = "bg-muted text-muted-foreground"; }
  return (
    <div>
      <span className={cn("inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium", style)}>
        <Icon className="h-3.5 w-3.5" aria-hidden />{text}
        {final.regenerations > 0 && !final.low_confidence && " · after a stricter retry"}
      </span>
      {final.low_confidence && final.unsupported_sentences.length > 0 && (
        <details className="mt-2 text-xs text-muted-foreground">
          <summary className="cursor-pointer">These statements may not be supported by the passages (underlined above)</summary>
          <ul className="mt-1 list-disc space-y-1 pl-5">{final.unsupported_sentences.map((s) => <li key={s}>{s}</li>)}</ul>
        </details>
      )}
    </div>
  );
}
