import { Link } from "react-router-dom";
import { Card } from "@/components/ui/card";

const FLOW = ["20 doc pages", "Chunk (A or B)", "Embed + index", "Retrieve top-k", "Score check", "LLM answer + citations"];

export default function About() {
  return (
    <div className="mx-auto max-w-3xl space-y-8 px-4 py-10">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight">About SourceScope</h1>
        <p className="mt-2 text-sm text-muted-foreground">
          A retrieval-augmented assistant over 20 FastAPI documentation pages, built to be inspected rather than trusted blindly.
        </p>
      </header>

      <section>
        <h2 className="mb-3 font-semibold">Architecture</h2>
        <div className="flex flex-wrap items-center gap-2 text-sm">
          {FLOW.map((step, i) => (
            <span key={step} className="flex items-center gap-2">
              <Card className="px-3 py-1.5">{step}</Card>{i < FLOW.length - 1 && <span className="text-muted-foreground" aria-hidden>→</span>}
            </span>
          ))}
        </div>
        <p className="mt-3 text-sm text-muted-foreground">
          Pages are cached once, split into chunks, embedded, and stored in a vector database (one collection per chunking strategy). A question is
          embedded the same way, and the closest chunks are retrieved. If even the best chunk scores below a cut-off, no answer is generated. Otherwise
          the LLM gets the numbered passages with strict rules, and its answer streams back with [n] citations that map to those passages.
        </p>
      </section>

      <section>
        <h2 className="mb-3 font-semibold">Design decisions</h2>
        <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
          <li><b className="text-foreground">Passages are always visible.</b> When an answer is wrong you can tell whether the wrong passage was retrieved or the right one was misread.</li>
          <li><b className="text-foreground">Two layers of abstention.</b> A similarity cut-off skips the model entirely; the prompt also tells the model to say it could not find enough information.</li>
          <li><b className="text-foreground">Retrieval and answers are measured separately.</b> Retrieval is scored automatically; answer quality is labelled by hand against a fixed set of 30 questions written before tuning.</li>
          <li><b className="text-foreground">Two chunking strategies.</b> A: fixed 500 characters with 50 overlap. B: heading-aware, about 1000 with 150 overlap. Both are evaluated on identical questions.</li>
        </ul>
      </section>

      <section>
        <h2 className="mb-3 font-semibold">Limitations</h2>
        <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
          <li>Retrieval grounds an answer; it does not guarantee it is correct. The model can still misread a correct passage.</li>
          <li>Similarity scores are not probabilities. The cut-off is tuned on only 30 questions, so abstention figures are optimistic.</li>
          <li>Knowledge is limited to a snapshot of 20 pages. Newer or unlisted documentation is not covered.</li>
          <li>Citations are checked only for valid passage numbers here; whether a cited passage truly supports a claim is judged during evaluation.</li>
        </ul>
      </section>

      <p className="text-sm">See the measured numbers on the <Link to="/eval" className="text-primary underline">Evaluation Lab</Link> page.</p>
    </div>
  );
}
