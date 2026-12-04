import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { RetrievalMode, Strategy } from "@/lib/api";

// Zustand = a tiny global store. Any component can read/write these settings without
// passing props down. `persist` saves them to localStorage so they survive a refresh.
interface SettingsState {
  strategy: Strategy;
  topK: number;
  theme: "light" | "dark";
  debug: boolean;
  mode: "simple" | "agentic";
  retrieval: RetrievalMode;
  rerank: boolean;
  setStrategy: (s: Strategy) => void;
  setTopK: (k: number) => void;
  setDebug: (d: boolean) => void;
  setMode: (m: "simple" | "agentic") => void;
  setRetrieval: (r: RetrievalMode) => void;
  setRerank: (r: boolean) => void;
  toggleTheme: () => void;
}

export const useSettings = create<SettingsState>()(
  persist(
    (set) => ({
      strategy: "A",
      topK: 5,
      debug: false,
      mode: "simple",
      retrieval: "vector",
      rerank: false,
      theme: window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light",
      setStrategy: (strategy) => set({ strategy }),
      setTopK: (topK) => set({ topK }),
      setDebug: (debug) => set({ debug }),
      setMode: (mode) => set({ mode }),
      setRetrieval: (retrieval) => set({ retrieval }),
      setRerank: (rerank) => set({ rerank }),
      toggleTheme: () => set((s) => ({ theme: s.theme === "dark" ? "light" : "dark" })),
    }),
    { name: "sourcescope-settings" }
  )
);
