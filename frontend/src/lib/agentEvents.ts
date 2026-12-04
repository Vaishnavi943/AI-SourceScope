// Pure state machine for the agentic SSE stream (no React, so it can be unit-tested with plain Node).
// The hook feeds every server event through reduceAgentEvent and renders the resulting state.

export type StepStatus = "running" | "paused" | "done";

export interface TimelineStep {
  id: number;
  node: string;
  detail?: string;      // e.g. the query a `retrieve` task is searching
  status: StepStatus;
  summary?: string;
  ms?: number;
}

export interface Clarification { thread_id: string; question: string; options: string[] }

export type AgentStatus = "idle" | "running" | "paused" | "done" | "error";

export interface AgentState<F = any> { // eslint-disable-line @typescript-eslint/no-explicit-any
  status: AgentStatus;
  question: string;
  threadId: string | null;
  steps: TimelineStep[];
  answer: string;                 // streamed text; replaced when `generate` starts again, and by the final answer
  clarification: Clarification | null;
  final: F | null;
  error: string | null;
}

export function startTurn<F = any>(question: string, threadId: string): AgentState<F> { // eslint-disable-line @typescript-eslint/no-explicit-any
  return { status: "running", question, threadId, steps: [], answer: "", clarification: null, final: null, error: null };
}

export const idleState = <F = any>(): AgentState<F> => ({ // eslint-disable-line @typescript-eslint/no-explicit-any
  status: "idle", question: "", threadId: null, steps: [], answer: "", clarification: null, final: null, error: null,
});

/** The user answered a clarification: keep the timeline, go back to running. */
export function resumeTurn<F>(s: AgentState<F>): AgentState<F> {
  return { ...s, status: "running", clarification: null, error: null };
}

export function reduceAgentEvent<F>(s: AgentState<F>, event: string, data: any): AgentState<F> { // eslint-disable-line @typescript-eslint/no-explicit-any
  switch (event) {
    case "node_start": {
      // After a pause the interrupted node starts again from its first line: reuse its row instead of adding a duplicate.
      const paused = s.steps.findIndex((x) => x.node === data.node && x.status === "paused");
      const steps: TimelineStep[] = paused >= 0
        ? s.steps.map((x, i) => (i === paused ? { ...x, status: "running" } : x))
        : [...s.steps, { id: s.steps.length, node: data.node, detail: data.detail, status: "running" }];
      // `generate` runs again after a failed grounding check: the new answer replaces the old one.
      return { ...s, status: "running", steps, answer: data.node === "generate" ? "" : s.answer };
    }
    case "node_end": {
      const i = s.steps.findIndex((x) => x.node === data.node && x.status === "running");
      const done: Partial<TimelineStep> = { status: "done", summary: data.summary, ms: data.ms };
      const steps: TimelineStep[] = i >= 0
        ? s.steps.map((x, j) => (j === i ? { ...x, ...done } : x))
        : [...s.steps, { id: s.steps.length, node: data.node, ...done } as TimelineStep];
      return { ...s, steps };
    }
    case "token":
      return { ...s, answer: s.answer + data.text };
    case "interrupt":
      return {
        ...s, status: "paused", threadId: data.thread_id ?? s.threadId,
        steps: s.steps.map((x) => (x.node === "ask_clarification" && x.status === "running" ? { ...x, status: "paused" } : x)),
        clarification: { thread_id: data.thread_id, question: data.question, options: data.options ?? [] },
      };
    case "final":
      return {
        ...s, status: "done", final: data, answer: data.answer, threadId: data.thread_id ?? s.threadId, clarification: null,
        steps: s.steps.map((x) => (x.status === "running" ? { ...x, status: "done" } : x)),
      };
    case "error":
      return { ...s, status: "error", error: data.message ?? "Unknown error" };
    default:
      return s;
  }
}
