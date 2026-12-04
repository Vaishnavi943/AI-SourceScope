# SourceScope

**A documentation assistant that shows its sources.** Ask a question about 20 FastAPI documentation pages and get an answer with
clickable citations, the exact passages it was built from, and an honest *"I couldn't find enough information"* when the
documents don't contain the answer. An **Evaluation Lab** measures retrieval and answer quality separately, compares two chunking
strategies, and tests whether an agentic (LangGraph) version actually beats simple RAG, including what it costs.

| | |
|---|---|
| ![Ask page](docs/screenshots/ask.svg) | ![Agentic mode](docs/screenshots/agentic.svg) |
| ![Evaluation Lab](docs/screenshots/eval.svg) | ![Search](docs/screenshots/search.svg) |

*(Placeholders: see [docs/screenshots/README.md](docs/screenshots/README.md) for the shots to capture.)*

## What it does
- **Cited answers, evidence on screen.** Retrieved passages sit beside every answer with title, section, similarity score and a link to the real page. Clicking `[2]` jumps to passage 2.
- **Abstains instead of guessing.** Two layers: a similarity cut-off skips the model entirely, and the prompt tells the model to decline when the passages don't contain the answer.
- **Two chunking strategies** (A: 500 characters / 50 overlap; B: heading-aware, about 1000 / 150) in separate Chroma collections, switchable per request.
- **Optional retrieval upgrades**, each evaluated before use: hybrid BM25 + vector search (Reciprocal Rank Fusion) and a cross-encoder reranker.
- **Agentic mode (LangGraph):** routes the question, splits multi-part ones, resolves follow-ups, grades every retrieved passage, rewrites weak searches, verifies the answer against its sources, asks a clarifying question when the message is too vague, and remembers the conversation. You can watch every step live, view the path through the graph, and replay any saved run.
- **Evaluation Lab:** 30 frozen questions (20 answerable, 10 unanswerable) plus a small conversation set. Hit@k and MRR for retrieval; hand-labelled correctness, citation support, abstention and hallucination for answers; failures tagged as retrieval, grader or generation failures.

## Architecture
```mermaid
flowchart LR
  UI["React + Vite UI<br/>Ask, Search, Library, Eval, About"]
  subgraph API["FastAPI service"]
    SIMPLE["Simple pipeline<br/>retrieve, abstain?, answer"]
    AGENT["LangGraph agent<br/>route, grade, rewrite, verify"]
    RET["Retriever<br/>vector, hybrid BM25 + RRF, rerank"]
  end
  CHROMA[("Chroma<br/>docs_A and docs_B")]
  LLM[["LLM provider<br/>Claude, OpenAI or Groq"]]
  STATE[("SQLite or Postgres<br/>checkpoints, query log, feedback")]
  UI -- "SSE + JSON" --> SIMPLE
  UI -- "SSE + JSON" --> AGENT
  SIMPLE --> RET
  AGENT --> RET
  RET --> CHROMA
  SIMPLE --> LLM
  AGENT --> LLM
  SIMPLE --> STATE
  AGENT --> STATE
```

**Indexing (offline, once)** &nbsp; 20 pages → clean Markdown → chunk (A or B) → embed → Chroma.
**Answering** &nbsp; question → embed → top-k passages → score check (abstain if too low) → LLM with numbered passages → answer with `[n]` citations that map to those passages.
The agent's full graph, with a worked example of how state flows, is in [docs/AGENT_GRAPH.md](docs/AGENT_GRAPH.md); its HTTP/SSE contract is in [docs/AGENT_API.md](docs/AGENT_API.md).

## Quick start (local)
Needs Python 3.11, Node 20+ (22.6+ to run the frontend unit tests) and an API key for Claude, OpenAI or Groq.

```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # add your API key; pick LLM_PROVIDER / LLM_MODEL
python scripts/fetch_docs.py               # download and cache the 20 pages (commit backend/data/raw afterwards)
python scripts/build_index.py --strategy all
uvicorn app.main:app --reload              # API on :8000, docs at /docs

# frontend (second terminal)
cd frontend
cp .env.example .env                       # VITE_API_URL=http://localhost:8000
npm install && npm run dev                 # http://localhost:5173
```

No LLM call is needed to try retrieval: open `/search`. Try the agent from the terminal with `python scripts/stream_client.py "how do I set it up?"`. If something is off, `python scripts/check_setup.py` (in `backend/`) diagnoses it and prints the fix.

## Configuration
Everything is an environment variable (see [backend/.env.example](backend/.env.example) and the full table in [docs/DEPLOY.md](docs/DEPLOY.md)). The ones that matter most:

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER`, `LLM_MODEL`, `*_API_KEY` | which model answers (claude, openai or groq) |
| `EMBEDDING_PROVIDER` | `local` (bge-small, default) or `openai`. Changing it requires rebuilding the index |
| `ABSTAIN_THRESHOLD` | similarity cut-off; **set it from your retrieval evaluation**, not the placeholder |
| `RETRIEVAL_MODE`, `RERANK` | `vector` and off by default; switch only if the ablation shows a clear gain |
| `MAX_REWRITES`, `MAX_REGENERATIONS`, `MIN_RELEVANT_CHUNKS` | the agent's loop limits (the loops cannot run forever) |
| `CHECKPOINTER` | `sqlite` (default), `postgres` or `memory` for agent conversation memory |
| `RATE_LIMIT_PER_HOUR`, `DAILY_REQUEST_CAP` | cost protection for a public demo (off by default) |

## Evaluation workflow
```bash
cd backend
python eval/run_retrieval_eval.py --validate          # check gold docs/sections against the cached pages
python eval/run_retrieval_eval.py --freeze            # lock the 30 questions BEFORE tuning anything
python eval/run_retrieval_eval.py                     # Hit@k, MRR, score histograms, threshold suggestion
python eval/run_retrieval_ablation.py                 # does hybrid search / reranking help? (optional)
python eval/run_answer_eval.py validate               # conversation set
python eval/run_answer_eval.py run                    # Simple-A, Simple-B and the agent
python eval/run_answer_eval.py sheet                  # label the CSVs by hand (eval/labels/LABELING_GUIDE.md)
python eval/run_answer_eval.py analyze --price-in 3 --price-out 15    # prices optional (USD per 1M tokens)
python scripts/update_readme_results.py               # copies the headline table below from docs/RESULTS.md
```
Retrieval is scored automatically; answers are labelled by hand (an LLM judge is available but is never final). Every number shown in the UI and below comes from these scripts.

## Results
<!-- RESULTS:START -->
_Not published yet._ Run the evaluation (above), then `python scripts/update_readme_results.py` fills this table from `docs/RESULTS.md`. No number in this project is typed by hand.
<!-- RESULTS:END -->

## Project structure
```
backend/
  app/ingest/      loader (fetch + clean), sections (anchors), chunkers (A and B)
  app/rag/         embeddings, vectorstore (Chroma), retriever (vector / hybrid / rerank), prompts, pipeline, graph/ (LangGraph agent)
  app/api/         search, ask (SSE), threads, feedback, eval, limits (rate limiting)
  app/db/          SQLModel tables: query log, feedback, threads
  eval/            frozen questions, metrics, retrieval eval + ablation, answer eval, report generator
  scripts/         fetch_docs, build_index, CLI clients, smoke_test, update_readme_results
  tests/           pytest suite (fakes: no model, network or vector DB needed)
frontend/src/      pages (Home, Ask, Search, Library, Eval, About), components, hooks, lib (SSE, agent event reducer, graph maths)
docs/              AGENT_GRAPH, AGENT_API, DEPLOY, RESULTS (generated), DEMO_SCRIPT, CHECKLIST
```

## Tests and CI
```bash
cd backend && python -m pytest        # chunkers, retriever, abstention logic, rate limiter, agent graph, evaluation, API
cd frontend && npm test               # agent event reducer, graph path maths, underline plugin
```
GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint, the backend tests and the frontend tests + type-check/build on every push and pull request. A manual workflow builds the Docker image.

## Deployment
Backend as a Docker image (the vector index is built into the image, so the container starts ready) on Render or Railway; frontend as a static Vite build on Vercel or Netlify with an SPA rewrite. Step by step, with the environment-variable table, sizing and security notes: **[docs/DEPLOY.md](docs/DEPLOY.md)**. After deploying: `python backend/scripts/smoke_test.py https://your-api-url --agentic`.

## Limitations (honest ones)
- Retrieval grounds an answer; it does not guarantee it is correct. The model can still misread a correct passage, which is why passages are always shown and the evaluation separates retrieval failures from generation failures.
- 30 evaluation questions is small: one question moves a rate by about 3 points, and the abstention cut-off was tuned on the same questions, so abstention figures are optimistic.
- Similarity scores are not probabilities and are only comparable within one embedding model.
- The knowledge base is a snapshot of 20 pages; newer or unlisted documentation is not covered.
- Gold sections are matched by heading text, so retrieval hit rates depend on that matching.
- The deployment's rate limiter is in-memory and per instance; SQLite state suits a single instance.
- No authentication. Questions are logged to the database: tell users if you deploy it publicly.

## Future work
Cross-document comparison questions in the frozen set; a larger, double-labelled evaluation; reranker score as an abstention signal; streaming the agent's retrieved passages before the answer; per-user auth and a shared rate-limit store; Postgres for the query log; more documentation sets.

## Licence
Not chosen yet: add a `LICENSE` file before publishing. The FastAPI documentation belongs to its authors; this project only indexes and links to it.
