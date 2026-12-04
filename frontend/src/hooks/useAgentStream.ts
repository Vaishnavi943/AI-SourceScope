import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, type AgentFinal, type RetrievalMode, type Strategy } from "@/lib/api";
import { idleState, reduceAgentEvent, resumeTurn, startTurn, type AgentState } from "@/lib/agentEvents";
import { readSSE } from "@/lib/sse";

export interface AskOptions { threadId: string; strategy: Strategy; k: number; retrieval: RetrievalMode; rerank: boolean }

/** Streams POST /ask (agentic) and POST /ask/resume. All the state logic lives in lib/agentEvents.ts. */
export function useAgentStream() {
  const [state, setState] = useState<AgentState<AgentFinal>>(idleState<AgentFinal>());
  const latest = useRef(state);
  latest.current = state;
  const abortRef = useRef<AbortController | null>(null);

  const cancel = useCallback(() => { abortRef.current?.abort(); abortRef.current = null; }, []);
  useEffect(() => cancel, [cancel]);
  const reset = useCallback(() => { cancel(); setState(idleState<AgentFinal>()); }, [cancel]);

  const consume = useCallback(async (path: string, body: unknown) => {
    cancel();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      let res: Response;
      try {
        res = await fetch(`${API_BASE}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: ctrl.signal });
      } catch (e) {
        if ((e as Error).name === "AbortError") throw e;
        throw new Error(`Cannot reach the API at ${API_BASE}. Is the backend running?`);
      }
      if (!res.ok || !res.body) {
        const err = await res.json().catch(() => null);
        throw new Error(typeof err?.detail === "string" ? err.detail : `Request failed (${res.status})`);
      }
      for await (const { event, data } of readSSE(res.body)) setState((s) => reduceAgentEvent(s, event, data));
      setState((s) => (s.status === "running" ? { ...s, status: "error", error: "The stream ended before the answer was complete." } : s));
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setState((s) => ({ ...s, status: "error", error: (e as Error).message }));
    }
  }, [cancel]);

  const ask = useCallback((question: string, o: AskOptions) => {
    setState(startTurn<AgentFinal>(question, o.threadId));
    return consume("/ask", { question, mode: "agentic", thread_id: o.threadId, strategy: o.strategy, k: o.k, retrieval: o.retrieval, rerank: o.rerank });
  }, [consume]);

  const resume = useCallback((choice: string) => {
    const threadId = latest.current.threadId;
    if (!threadId) return Promise.resolve();
    setState((s) => resumeTurn(s));
    return consume("/ask/resume", { thread_id: threadId, choice });
  }, [consume]);

  return { ...state, ask, resume, cancel, reset };
}
