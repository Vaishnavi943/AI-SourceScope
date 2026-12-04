// Static picture of the LangGraph agent (mirrors backend/app/rag/graph/build.py) plus the maths that decides which
// nodes and edges to highlight for one run. Pure functions: no React, no React Flow.

export interface GNode { id: string; label: string; x: number; y: number; io?: boolean }
export interface GEdge { source: string; target: string; label?: string; loop?: boolean }

export const GRAPH_NODES: GNode[] = [
  { id: "start", label: "Start", x: 330, y: -100, io: true },
  { id: "route_question", label: "Route question", x: 300, y: 0 },
  { id: "direct_reply", label: "Direct reply", x: -40, y: 120 },
  { id: "prepare_clarification", label: "Prepare question", x: 120, y: 120 },
  { id: "ask_clarification", label: "Ask user", x: 120, y: 240 },
  { id: "contextualize", label: "Contextualize", x: 480, y: 120 },
  { id: "decompose", label: "Decompose", x: 640, y: 120 },
  { id: "retrieve", label: "Retrieve", x: 300, y: 360 },
  { id: "grade_documents", label: "Grade passages", x: 300, y: 480 },
  { id: "rewrite_query", label: "Rewrite query", x: 40, y: 600 },
  { id: "generate", label: "Generate answer", x: 300, y: 600 },
  { id: "abstain", label: "Abstain", x: 580, y: 600 },
  { id: "check_grounding", label: "Check grounding", x: 500, y: 720 },
  { id: "finalize", label: "Save to memory", x: 300, y: 840 },
  { id: "end", label: "End", x: 330, y: 940, io: true },
];

export const GRAPH_EDGES: GEdge[] = [
  { source: "start", target: "route_question" },
  { source: "route_question", target: "direct_reply" },
  { source: "route_question", target: "prepare_clarification" },
  { source: "route_question", target: "contextualize" },
  { source: "route_question", target: "decompose" },
  { source: "route_question", target: "retrieve" },
  { source: "prepare_clarification", target: "ask_clarification" },
  { source: "ask_clarification", target: "retrieve" },
  { source: "contextualize", target: "retrieve" },
  { source: "decompose", target: "retrieve" },
  { source: "retrieve", target: "grade_documents" },
  { source: "grade_documents", target: "generate", label: "enough relevant" },
  { source: "grade_documents", target: "rewrite_query", label: "too few" },
  { source: "grade_documents", target: "abstain", label: "no retries left" },
  { source: "rewrite_query", target: "retrieve", label: "retry", loop: true },
  { source: "generate", target: "check_grounding" },
  { source: "generate", target: "finalize", label: "model declined" },
  { source: "check_grounding", target: "generate", label: "regenerate", loop: true },
  { source: "check_grounding", target: "finalize" },
  { source: "direct_reply", target: "finalize" },
  { source: "abstain", target: "finalize" },
  { source: "finalize", target: "end" },
];

export const edgeKey = (source: string, target: string) => `${source}>${target}`;

export interface PathInfo {
  visited: Set<string>;
  edgeCounts: Record<string, number>;
  current: string | null;   // the node still running / waiting, if the run is not finished
}

/** `order` = node names in the order they ran (timeline or saved trace).
 *  Parallel `retrieve` tasks repeat the same name, so consecutive duplicates collapse into one visit.
 *  `finalize` and `end` leave no trace entry; they are added when the run finished. */
export function computePath(order: string[], finished: boolean): PathInfo {
  const seq: string[] = ["start"];
  for (const n of order) if (seq[seq.length - 1] !== n) seq.push(n);
  if (finished) seq.push("finalize", "end");
  const known = new Set(GRAPH_EDGES.map((e) => edgeKey(e.source, e.target)));
  const edgeCounts: Record<string, number> = {};
  for (let i = 1; i < seq.length; i++) {
    const k = edgeKey(seq[i - 1], seq[i]);
    if (known.has(k)) edgeCounts[k] = (edgeCounts[k] ?? 0) + 1;
  }
  return { visited: new Set(seq), edgeCounts, current: finished ? null : seq[seq.length - 1] };
}

export const NODE_LABELS: Record<string, string> = {
  route_question: "Routing the question", direct_reply: "Replying directly", contextualize: "Resolving the follow-up",
  decompose: "Splitting the question", prepare_clarification: "Preparing a question", ask_clarification: "Waiting for your answer",
  retrieve: "Searching the documents", grade_documents: "Grading the passages", rewrite_query: "Rewriting the query",
  generate: "Writing the answer", check_grounding: "Checking the answer against the sources", abstain: "Abstaining",
};
