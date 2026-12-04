import { Link } from "react-router-dom";
import { BarChart3, Eye, FileText, MessageSquareQuote, Scissors, Search, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

const STEPS = [
  { icon: FileText, title: "Read", text: "20 documentation pages are cached once." },
  { icon: Scissors, title: "Chunk", text: "Cut into passages, two strategies compared." },
  { icon: Search, title: "Retrieve", text: "Your question finds the closest passages." },
  { icon: MessageSquareQuote, title: "Answer", text: "The LLM answers with [1], [2] citations." },
];
const FEATURES = [
  { icon: Eye, title: "Evidence beside every answer", text: "Passages, sources and similarity scores are always on screen, so you can verify instead of trust." },
  { icon: ShieldCheck, title: "Says when it doesn't know", text: "If the documents don't contain the answer, it says so rather than guessing." },
  { icon: BarChart3, title: "Measured, not claimed", text: "A fixed 30-question evaluation reports retrieval and answer quality separately, failures included." },
];

export default function Home() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-16 sm:py-24">
      <section className="text-center">
        <h1 className="text-4xl font-bold tracking-tight sm:text-6xl">Answers you can <span className="text-primary">check</span></h1>
        <p className="mx-auto mt-5 max-w-xl text-muted-foreground">
          SourceScope answers questions about 20 FastAPI documentation pages and shows the exact passages behind every answer,
          so you can see why it is right, or why it is wrong.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <Link to="/ask"><Button className="h-11 px-6">Ask a question</Button></Link>
          <Link to="/eval"><Button variant="outline" className="h-11 px-6">See the results</Button></Link>
        </div>
      </section>

      <section className="mt-20">
        <h2 className="text-center text-sm font-semibold uppercase tracking-wide text-muted-foreground">How it works</h2>
        <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s, i) => (
            <Card key={s.title} className="p-5">
              <div className="flex items-center gap-2"><s.icon className="h-5 w-5 text-primary" aria-hidden /><span className="text-xs text-muted-foreground">Step {i + 1}</span></div>
              <p className="mt-3 font-semibold">{s.title}</p>
              <p className="mt-1 text-sm text-muted-foreground">{s.text}</p>
            </Card>
          ))}
        </div>
      </section>

      <section className="mt-12 grid gap-3 md:grid-cols-3">
        {FEATURES.map((f) => (
          <Card key={f.title} className="p-5">
            <f.icon className="h-5 w-5 text-primary" aria-hidden />
            <p className="mt-3 font-semibold">{f.title}</p>
            <p className="mt-1 text-sm text-muted-foreground">{f.text}</p>
          </Card>
        ))}
      </section>
    </div>
  );
}
