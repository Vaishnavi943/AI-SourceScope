// All backend calls live here. The base URL comes from .env (VITE_API_URL) at build time.
const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export type Strategy = "A" | "B";
export type RetrievalMode = "vector" | "hybrid";

export interface SearchResult {
  rank: number;
  chunk_id: string;
  score: number; // 0-1, higher = more similar
  distance: number;
  text: string;
  doc_id: string;
  title: string;
  url: string;
  section_heading: string;
  section_path: string;
  strategy: Strategy;
  // present only when hybrid search / reranking was used
  vector_rank?: number;
  bm25_rank?: number;
  rrf_score?: number;
  rerank_score?: number;
  // present on agentic runs (graded passages)
  relevant?: boolean;
  reason?: string;
  orig_rank?: number;
}

export interface SearchResponse {
  query: string;
  strategy: Strategy;
  k: number;
  top_score: number | null;
  retrieval: RetrievalMode;
  rerank: boolean;
  results: SearchResult[];
  timings: { embed_ms: number; search_ms: number; total_ms?: number };
}

export interface DocumentInfo {
  doc_id: string;
  title: string;
  url: string;
  n_chars: number;
  n_headings: number;
  chunks: Record<Strategy, number>;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new Error(`Cannot reach the API at ${BASE}. Is the backend running?`);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : res.statusText;
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const search = (req: { query: string; strategy: Strategy; k: number; retrieval?: RetrievalMode; rerank?: boolean }) =>
  request<SearchResponse>("/search", { method: "POST", body: JSON.stringify(req) });

export const getDocuments = () =>
  request<{ count: number; documents: DocumentInfo[] }>("/documents");

export const API_BASE = BASE;

export interface Citation { n: number; chunk_id: string; title: string; url: string }

export interface AskFinal {
  answer: string;
  citations: Citation[];
  invalid_citations: number[];
  passages: SearchResult[];
  abstained: boolean;
  abstain_reason: "low_score" | "llm" | null;
  top_score: number;
  threshold: number;
  timings: Record<string, number | null>;
  usage: { input_tokens: number | null; output_tokens: number | null } | null;
  model: string | null;
  prompt: { system: string; user: string } | null;
  strategy: Strategy;
  k: number;
  retrieval?: RetrievalMode;
  rerank?: boolean;
  query_id: number;
}

export type FeedbackTag = "wrong_passage" | "misread_passage" | "other";

export const postFeedback = (body: { query_id: number; rating: "up" | "down"; tag?: FeedbackTag; comment?: string }) =>
  request<{ id: number }>("/feedback", { method: "POST", body: JSON.stringify(body) });

export interface ChunkInfo {
  chunk_id: string;
  chunk_index: number;
  section_heading: string;
  section_path: string;
  url: string;
  char_start: number;
  text: string;
}

export const getDocumentChunks = (docId: string, strategy: Strategy) =>
  request<{ doc_id: string; strategy: Strategy; count: number; chunks: ChunkInfo[] }>(
    `/documents/${encodeURIComponent(docId)}/chunks?strategy=${strategy}`
  );

// ---------- evaluation results (GET /eval/results) ----------
export interface EvalPassage extends SearchResult { gold?: boolean }

export interface EvalRow {
  id: string;
  type: string;
  question: string;
  answerable: boolean;
  reference_answer: string | null;
  answer: string;
  abstained: boolean | null;
  abstain_reason: string | null;
  label: string | null;
  label_source: "manual" | "llm" | "auto" | "error" | null;
  citation_supported: string | null;
  top_score: number | null;
  gold_in_topk: boolean | null;
  failure: string | null;
  citations: Citation[];
  invalid_citations: number[];
  passages: EvalPassage[];
  error: string | null;
  total_ms: number | null;
  n_llm_calls?: number;
  history?: ChatMessage[] | null;
  // agentic pipeline only
  route?: string | null;
  search_query?: string | null;
  sub_queries?: string[];
  retries?: number;
  regenerations?: number;
  grounded?: boolean | null;
  low_confidence?: boolean;
  unsupported_sentences?: string[];
  trace?: TraceEntry[];
  dropped?: EvalPassage[];
  gold_in_retrieved?: boolean | null;
}

export interface AnswerMetrics {
  n_answerable: number;
  n_unanswerable: number;
  n_errors: number;
  labels_complete: boolean;
  missing_labels: string[];
  counts: Record<string, number>;
  accuracy_strict: number | null;
  accuracy_lenient: number | null;
  accuracy_when_answered: number | null;
  false_abstention_rate: number | null;
  false_abstentions: number;
  correct_abstention_rate: number | null;
  correct_abstentions: number;
  citation_correct_rate: number | null;
  citation_checked: number;
  citation_yes: number;
  citation_no: number;
  uncited_answers: number;
  invalid_citation_answers: number;
  hallucination_rate: number | null;
  failure_counts: Record<string, number>;
  latency: { mean_total_ms: number | null; mean_total_ms_answered: number | null };
  tokens: { mean_input: number | null; mean_output: number | null };
  per_question_cost: { mean_input_tokens: number; mean_output_tokens: number; mean_llm_calls: number; mean_cost_usd: number | null; total_cost_usd: number | null };
  gold_coverage: number | null;
  agent: AgentMetrics | null;
}

export interface AgentMetrics {
  n_questions: number;
  routes: Record<string, number>;
  rewrite_rate: number;
  questions_rewritten: number;
  rewrites_on_unanswerable: number;
  rewrite_answerable: number;
  rewrite_gold_missing_at_start: number;
  rewrite_fixed: number;
  rewrite_fixed_of_missing: number;
  rewrite_fix_rate: number | null;
  mean_retries: number | null;
  mean_regenerations: number | null;
  grounding_flagged: number;
  low_confidence_answers: number;
  wrong_answers: number | null;
  wrong_flagged: number | null;
  grounding_catch_rate: number | null;
  correct_answers_flagged: number | null;
  grounding_false_alarm_rate: number | null;
}

export interface AgentVsSimple {
  baseline: string;
  good_outcomes_agent: number | null;
  good_outcomes_base: number | null;
  delta_good_outcomes: number | null;
  verdict: string;
  latency_x: number | null;
  tokens_x: number | null;
  llm_calls_agent: number;
  llm_calls_base: number;
  cost_x: number | null;
}

/** Pipeline keys: "A" and "B" (simple RAG with that chunking) and "AGENT" (the LangGraph agent). */
export type PipelineKey = string;

export interface RetrievalSummary {
  timestamp: string;
  questions_sha256: string;
  metrics: Record<string, number>;
}

export interface ConversationSummary {
  answers_ts: string;
  n_items: number;
  label_status: Record<string, { complete: boolean; missing: string[]; stale: string[] }>;
  pipeline_names: Record<PipelineKey, string>;
  strategies: Record<PipelineKey, AnswerMetrics>;
  per_question: Record<PipelineKey, EvalRow[]>;
  agent_vs_simple: AgentVsSimple | null;
}

export interface EvalSummary {
  timestamp: string;
  answers_ts: string;
  provisional: boolean;
  settings: {
    k: number; threshold: number; model: string; embedding_id: string; questions_sha256: string; n_questions: number; gold_level: string;
    retrieval?: RetrievalMode; rerank?: boolean; agent_chunking?: Strategy | null; agent_chunking_reason?: string | null;
    prices_per_mtok?: { input: number; output: number } | null;
  };
  label_status: Record<string, { complete: boolean; missing: string[]; stale: string[] }>;
  label_sources: Record<string, number>;
  pipeline_names: Record<PipelineKey, string>;   // insertion order = display order
  strategies: Record<PipelineKey, AnswerMetrics>;
  per_question: Record<PipelineKey, EvalRow[]>;
  agent_vs_simple: AgentVsSimple | null;
  retrieval: Partial<Record<Strategy, RetrievalSummary>>;
  conversation?: ConversationSummary;
}

export const getEvalResults = () => request<EvalSummary>("/eval/results");

// ---------- retrieval upgrade ablation (GET /eval/ablation) ----------
export interface AblationRow {
  config: string;
  "hit@1": number; "hit@3": number; "hit@5": number; "mrr@10": number;
  mean_ms: number | null; p95_ms: number | null;
  d_mrr: number; d_hit3: number; latency_x: number | null; verdict: string;
}
export interface AblationSummary {
  timestamp: string;
  embedding_id: string;
  reranker_model: string;
  candidate_pool: number;
  n_answerable: number;
  strategies: Partial<Record<Strategy, { rows: AblationRow[]; flips: Record<string, { gained: string[]; lost: string[] }>; recommended: string }>>;
}

export const getAblation = () => request<AblationSummary>("/eval/ablation");

// ---------- agentic mode (POST /ask with mode "agentic", threads, run replay) ----------
export interface TraceEntry { node: string; summary: string; ms: number }

export interface AgentFinal {
  mode: "agentic";
  answer: string;
  citations: Citation[];
  invalid_citations: number[];
  passages: SearchResult[];     // the passages the answer was built from, numbered like the citations
  dropped: SearchResult[];      // retrieved but judged irrelevant (with the grader's reason)
  abstained: boolean;
  abstain_reason: "no_relevant_passages" | "off_topic" | "llm" | null;
  low_confidence: boolean;
  grounded: boolean | null;
  grounding_verified: boolean;
  unsupported_sentences: string[];
  route: string | null;
  route_reason: string | null;
  search_query: string | null;
  sub_queries: string[];
  retries: number;
  regenerations: number;
  top_score: number;
  trace: TraceEntry[];
  usage: { input_tokens: number; output_tokens: number };
  timings: { total_ms: number | null; llm_calls: number };
  strategy: Strategy;
  k: number;
  retrieval: RetrievalMode;
  rerank: boolean;
  clarified_with: string | null;
  turn_id: string | null;
  thread_id: string;
  run_id: string | null;
  query_id: number;
}

export interface ThreadInfo { id: string; title: string; created_at: string; updated_at: string; n_turns: number }
export interface ChatMessage { role: "user" | "assistant"; content: string }
export interface RunSummary { run_id: string; turn_id: string | null; question: string; abstained: boolean; low_confidence: boolean; retries: number; answer: string }
export interface ThreadDetail extends ThreadInfo {
  messages: ChatMessage[];
  pending_clarification: { node: string; question: string; options: string[] } | null;
  runs: RunSummary[];
}
export interface ReplayStep {
  checkpoint_id: string;
  entries: TraceEntry[];
  state: {
    route: string | null; search_query: string | null; sub_queries: string[]; retries: number; regenerations: number;
    n_documents: number; n_graded: number; n_relevant: number; grounded: boolean | null; abstained: boolean;
    clarified_with: string | null; answer: string;
  };
}
export interface RunTrace {
  run_id: string; thread_id: string; turn_id: string | null; question: string;
  trace: TraceEntry[]; steps: ReplayStep[]; final: Partial<AgentFinal>;
}

export const getThreads = () => request<{ threads: ThreadInfo[] }>("/threads");
export const getThread = (id: string) => request<ThreadDetail>(`/threads/${encodeURIComponent(id)}`);
export const getRunTrace = (runId: string) => request<RunTrace>(`/runs/${encodeURIComponent(runId)}/trace`);

// ---------- backend health (is the answering model configured?) ----------
export interface Health {
  status: string;
  embedding: string;
  agentic: boolean;
  llm?: { provider: string; model: string; configured: boolean; problem: string | null };
}
export const getHealth = () => request<Health>("/health");
