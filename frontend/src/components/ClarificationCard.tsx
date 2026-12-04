import { useState, type FormEvent } from "react";
import { MessageCircleQuestion } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import type { Clarification } from "@/lib/agentEvents";

/** The agent paused because the question was too vague. Pick an option (or type your own) to resume the same run. */
export function ClarificationCard({ clarification, onChoose }: { clarification: Clarification; onChoose: (choice: string) => void }) {
  const [text, setText] = useState("");
  const submit = (e: FormEvent) => { e.preventDefault(); if (text.trim()) onChoose(text.trim()); };
  return (
    <Card className="border-primary/40 bg-primary/5 p-5">
      <div className="flex items-start gap-3">
        <MessageCircleQuestion className="mt-0.5 h-5 w-5 shrink-0 text-primary" aria-hidden />
        <div className="min-w-0 flex-1">
          <p className="font-semibold">{clarification.question}</p>
          <p className="mt-0.5 text-xs text-muted-foreground">The agent is paused and will continue from this point.</p>
          <div className="mt-3 flex flex-wrap gap-2">
            {clarification.options.map((o) => (
              <button key={o} type="button" onClick={() => onChoose(o)}
                      className="rounded-full border bg-card px-3 py-1.5 text-sm hover:border-primary hover:bg-primary/10">{o}</button>
            ))}
          </div>
          <form onSubmit={submit} className="mt-3 flex gap-2">
            <Input value={text} onChange={(e) => setText(e.target.value)} placeholder="Or type your own answer" aria-label="Your own answer" className="h-9" />
            <Button type="submit" size="sm" className="h-9" disabled={!text.trim()}>Send</Button>
          </form>
        </div>
      </div>
    </Card>
  );
}
