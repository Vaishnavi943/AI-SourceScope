import { useQuery } from "@tanstack/react-query";
import { AlertTriangle } from "lucide-react";
import { Card } from "@/components/ui/card";
import { API_BASE, getHealth } from "@/lib/api";

/** Tells a first-time user what is wrong BEFORE they hit an error: backend down, or no API key for the answering model. */
export function LlmStatusBanner() {
  const { data, error } = useQuery({ queryKey: ["health"], queryFn: getHealth, retry: false, refetchInterval: 10_000 });
  let text: string | null = null;
  if (error) {
    text = `Cannot reach the backend at ${API_BASE}. Start it with "uvicorn app.main:app --reload" (inside the backend folder), or fix VITE_API_URL in frontend/.env.`;
  } else if (data?.llm && !data.llm.configured) {
    text = `Answers are switched off: ${data.llm.problem}. Add it to backend/.env and restart the backend. Search and the retrieved passages still work.`;
  }
  if (!text) return null;
  return (
    <Card className="mb-4 flex items-start gap-3 border-amber-500/40 bg-amber-500/10 p-3 text-sm" role="status">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
      <p>{text}</p>
    </Card>
  );
}
