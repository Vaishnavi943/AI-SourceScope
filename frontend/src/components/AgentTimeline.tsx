import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { Ban, CircleHelp, Link2, ListChecks, Loader2, MessageCircleQuestion, PenLine, RefreshCw, Reply, Route, Scissors, Search, ShieldCheck, Sparkles } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { NODE_LABELS } from "@/lib/agentGraph";
import type { TimelineStep } from "@/lib/agentEvents";
import { cn } from "@/lib/utils";

const ICONS: Record<string, LucideIcon> = {
  route_question: Route, direct_reply: Reply, contextualize: Link2, decompose: Scissors, prepare_clarification: MessageCircleQuestion,
  ask_clarification: CircleHelp, retrieve: Search, grade_documents: ListChecks, rewrite_query: RefreshCw, generate: PenLine,
  check_grounding: ShieldCheck, abstain: Ban,
};

/** Live list of what the agent is doing. Each row animates in when its node starts and fills in when it ends. */
export function AgentTimeline({ steps }: { steps: TimelineStep[] }) {
  const reduce = useReducedMotion();
  const worked = steps.reduce((t, s) => t + (s.ms ?? 0), 0);
  return (
    <Card className="p-4">
      <div className="mb-3 flex items-baseline justify-between">
        <h2 className="text-sm font-semibold">Agent steps</h2>
        <span className="text-xs text-muted-foreground">{steps.length} steps · {Math.round(worked)} ms of work</span>
      </div>
      <ol className="space-y-3" aria-live="polite">
        <AnimatePresence initial={false}>
          {steps.map((s) => {
            const Icon = ICONS[s.node] ?? Sparkles;
            return (
              <motion.li key={s.id} layout={!reduce} initial={reduce ? false : { opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
                         transition={{ duration: 0.18 }} className="flex items-start gap-3 text-sm">
                <span className={cn("mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg",
                  s.status === "paused" ? "bg-amber-500/15 text-amber-600 dark:text-amber-400" : "bg-primary/10 text-primary")}>
                  <Icon className="h-4 w-4" aria-hidden />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="font-medium">{NODE_LABELS[s.node] ?? s.node}</span>
                  {s.detail && s.status !== "done" && <span className="ml-2 break-words text-xs text-muted-foreground">{s.detail}</span>}
                  {s.summary && <span className="block break-words text-xs text-muted-foreground">{s.summary}</span>}
                </span>
                <span className="mt-1 w-14 shrink-0 text-right text-xs tabular-nums text-muted-foreground">
                  {s.status === "running" ? <Loader2 className="ml-auto h-4 w-4 animate-spin" aria-label="running" />
                    : s.status === "paused" ? "waiting" : `${Math.round(s.ms ?? 0)} ms`}
                </span>
              </motion.li>
            );
          })}
        </AnimatePresence>
      </ol>
    </Card>
  );
}
