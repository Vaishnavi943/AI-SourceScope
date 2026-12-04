import AgenticAsk from "@/pages/AgenticAsk";
import SimpleAsk from "@/pages/SimpleAsk";
import { useSettings } from "@/store/useSettings";

/** One route, two experiences: the Simple / Agentic toggle (stored in settings) picks which page renders. */
export default function Ask() {
  const mode = useSettings((s) => s.mode);
  return mode === "agentic" ? <AgenticAsk /> : <SimpleAsk />;
}
