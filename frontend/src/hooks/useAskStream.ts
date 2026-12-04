import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, type AskFinal, type RetrievalMode, type SearchResult, type Strategy } from "@/lib/api";
import { readSSE } from "@/lib/sse";

export type AskStatus = "idle" | "retrieving" | "streaming" | "done" | "error";

export interface AskState {
  status: AskStatus;
  question: string;
  passages: SearchResult[];
  topScore: number | null;
  threshold: number | null;
  willAbstain: boolean;   // true when the score check already decided to abstain
  answer: string;         // grows token by token
  final: AskFinal | null;
  error: string | null;
}

const INITIAL: AskState = {
  status: "idle", question: "", passages: [], topScore: null, threshold: null,
  willAbstain: false, answer: "", final: null, error: null,
};

/** Calls POST /ask and folds the SSE events into one state object the UI can render. */
export function useAskStream() {
  const [state, setState] = useState<AskState>(INITIAL);
  const abortRef = useRef<AbortController | null>(null); // lets us cancel an in-flight request

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);
  useEffect(() => cancel, [cancel]); // cancel when the page unmounts

  const reset = useCallback(() => { cancel(); setState(INITIAL); }, [cancel]);

  const ask = useCallback(async (question: string, strategy: Strategy, k: number, retrieval: RetrievalMode = "vector", rerank = false) => {
    cancel();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setState({ ...INITIAL, status: "retrieving", question });
    try {
      let res: Response;
      try {
        res = await fetch(`${API_BASE}/ask`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, strategy, k, retrieval, rerank }), signal: ctrl.signal,
        });
      } catch (e) {
        if ((e as Error).name === "AbortError") throw e;
        throw new Error(`Cannot reach the API at ${API_BASE}. Is the backend running?`);
      }
      if (!res.ok || !res.body) {
        const body = await res.json().catch(() => null);
        throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${res.status})`);
      }
      for await (const { event, data } of readSSE(res.body)) {
        if (event === "retrieval") {
          setState((s) => ({ ...s, status: "streaming", passages: data.passages, topScore: data.top_score,
                             threshold: data.threshold, willAbstain: data.will_abstain }));
        } else if (event === "token") {
          setState((s) => ({ ...s, answer: s.answer + data.text }));
        } else if (event === "final") {
          setState((s) => ({ ...s, status: "done", final: data, passages: data.passages }));
        } else if (event === "error") {
          setState((s) => ({ ...s, status: "error", error: data.message }));
        }
      }
      setState((s) => (s.status === "streaming" || s.status === "retrieving")
        ? { ...s, status: "error", error: "The stream ended before the answer was complete." } : s);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setState((s) => ({ ...s, status: "error", error: (e as Error).message }));
    }
  }, [cancel]);

  return { ...state, ask, cancel, reset };
}
