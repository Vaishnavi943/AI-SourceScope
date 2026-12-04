export const FAIL_NAMES: Record<string, string> = {
  retrieval_failure: "Retrieval failure (gold passage not retrieved)",
  grader_failure: "Grader failure (gold passage retrieved but dropped by the grader)",
  generation_failure: "Generation failure (gold passage reached the model, answer still wrong)",
  "false_abstention:retrieval": "False abstention: gold passage not retrieved",
  "false_abstention:grader": "False abstention: gold passage dropped by the grader",
  "false_abstention:threshold": "False abstention: blocked by the score cut-off",
  "false_abstention:llm_declined": "False abstention: the model declined",
  answered_unanswerable: "Answered an unanswerable question",
  citation_mismatch: "Correct answer, unsupported citation",
  error: "Run error",
};

export const LABEL_STYLE: Record<string, string> = {
  correct: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400",
  partial: "bg-amber-500/15 text-amber-700 dark:text-amber-400",
  wrong: "bg-red-500/15 text-red-700 dark:text-red-400",
  hallucinated: "bg-red-500/15 text-red-700 dark:text-red-400",
  abstained: "bg-muted text-muted-foreground",
};

export const pct = (v: number | null | undefined, den?: number) =>
  v == null ? "n/a" : `${(v * 100).toFixed(1)}%${den ? ` (${Math.round(v * den)}/${den})` : ""}`;

export const mult = (v: number | null | undefined) => (v == null ? "n/a" : `${v.toFixed(1)}x`);
