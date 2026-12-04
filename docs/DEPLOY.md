# Deploying SourceScope

```
Browser ──► Vercel / Netlify (static React build)
              │  VITE_API_URL
              ▼
          Render / Railway (Docker: FastAPI + baked Chroma index)  ──►  LLM provider
              │
              └─ persistent disk: chat threads, query log, feedback   (/var/data)
```

## 0. Before you deploy
1. `cd backend && python scripts/fetch_docs.py` and **commit `backend/data/raw/`** (the cached pages). The Docker build uses them, so builds are reproducible and need no scraping.
2. Run the evaluation and commit `backend/eval/results/*_eval_summary.json` (and `*_ablation.json`). The `/eval` page and the API serve these files; the Docker image includes them.
3. Set `ABSTAIN_THRESHOLD` from your retrieval evaluation, not the 0.35 placeholder.
4. Run `npm run build` in `frontend/` once locally. CI does it too, but fixing a type error before a deploy is cheaper.
5. Add a `LICENSE`.

## 1. Build and try the image locally
```bash
docker build -t sourcescope-api backend/            # builds the index inside the image; downloads the embedding model once
docker run --rm -p 8000:8000 --env-file backend/.env sourcescope-api
python backend/scripts/smoke_test.py http://localhost:8000 --agentic
```
Add `--build-arg PRELOAD_RERANKER=true` only if you will run with `RERANK=true` (it bakes in about 1 GB). The image uses CPU-only PyTorch. I have not measured its size here; expect a few GB, dominated by PyTorch and the embedding model.

## 2. Backend on Render
1. Push the repo to GitHub. In Render: **New → Blueprint**, pick the repo; it reads [`render.yaml`](../render.yaml).
2. Fill the prompted secrets: `ANTHROPIC_API_KEY` (or the key for your provider) and `CORS_ORIGINS` (your frontend URL, set after step 3 and redeploy).
3. The blueprint mounts a disk at `/var/data` and points `SQLITE_URL` / `CHECKPOINT_DB` there, so threads and logs survive redeploys. The baked index lives in the image (`/app/data/chroma`), **not** on the disk: do not mount a disk over `/app/data`.
4. Sizing: the local embedding model, Chroma and the agent want about 2 GB RAM (the blueprint uses the 2 GB plan). I have not measured the footprint; the 512 MB tiers will likely be too small. Add the reranker and plan for a few GB more.
5. Check it: `python backend/scripts/smoke_test.py https://<your-service>.onrender.com --agentic`.

**Railway instead:** create a service from the repo with root directory `backend` (it uses [`backend/railway.json`](../backend/railway.json)), add the variables below, and attach a volume at `/var/data` with `SQLITE_URL=sqlite:////var/data/sourcescope.db` and `CHECKPOINT_DB=/var/data/checkpoints.sqlite`.

## 3. Frontend on Vercel (or Netlify)
- **Vercel:** import the repo, set **Root Directory = `frontend`**, add the environment variable `VITE_API_URL=https://<your-api-url>`, deploy. [`frontend/vercel.json`](../frontend/vercel.json) adds the rewrite that sends every path to `index.html`, so `/ask` and `/eval` survive a refresh and shared links.
- **Netlify:** [`frontend/netlify.toml`](../frontend/netlify.toml) sets the build, the `dist` folder and the same SPA redirect. Set `VITE_API_URL` in the site settings.
- `VITE_API_URL` is baked in at **build time**: changing it means rebuilding.
- Then set the API's `CORS_ORIGINS` to the frontend URL. For Vercel preview deployments use `CORS_ORIGIN_REGEX`, e.g. `https://sourcescope-.*\.vercel\.app`.

## 4. Updating
- **New or changed documentation:** run `fetch_docs.py`, commit `backend/data/raw`, redeploy (the index is rebuilt in the image). Changing the embedding provider or model also needs a rebuild, and old eval results no longer apply.
- **New evaluation results:** commit the new `*_eval_summary.json`, redeploy.

## Environment variables (backend)
| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `claude` | `claude`, `openai` or `groq` |
| `LLM_MODEL` | `claude-sonnet-5-5` | model name for that provider |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY` | empty | secrets; set only the one you use |
| `LLM_MAX_TOKENS` | `800` | cap on the answer length |
| `EMBEDDING_PROVIDER` | `local` | `local` (bge-small) or `openai`; **rebuild the index if you change it** |
| `EMBEDDING_MODEL`, `OPENAI_EMBEDDING_MODEL` | bge-small-en-v1.5, text-embedding-3-small | embedding model names |
| `TOP_K` | `5` | passages per question |
| `ABSTAIN_THRESHOLD` | `0.35` | abstain when the best vector similarity is below this |
| `RETRIEVAL_MODE` | `vector` | `vector` or `hybrid` |
| `RERANK` | `false` | cross-encoder rerank of the candidate pool |
| `CANDIDATE_POOL`, `RRF_K`, `RERANKER_MODEL` | 20, 60, bge-reranker-base | hybrid / rerank tuning |
| `MAX_REWRITES`, `MAX_REGENERATIONS` | 2, 1 | agent loop limits |
| `MIN_RELEVANT_CHUNKS` | `1` | relevant passages needed before the agent answers |
| `MAX_SUBQUERIES`, `MAX_GRADE_CHUNKS`, `MAX_CONTEXT_CHUNKS`, `HISTORY_WINDOW`, `GRAPH_RECURSION_LIMIT` | 3, 12, 8, 6, 40 | agent size limits |
| `CLARIFY_ENABLED` | `true` | let the agent ask a clarifying question |
| `CHECKPOINTER` | `sqlite` | agent memory store: `sqlite`, `postgres` or `memory` (lost on restart) |
| `CHECKPOINT_DB` | `data/checkpoints.sqlite` | SQLite file for agent memory |
| `DATABASE_URL` | empty | Postgres URL for `CHECKPOINTER=postgres` (`pip install langgraph-checkpoint-postgres "psycopg[binary,pool]"`) |
| `SQLITE_URL` | `sqlite:///data/sourcescope.db` | query log, feedback, thread index (SQLite only) |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | allowed browser origins, comma-separated |
| `CORS_ORIGIN_REGEX` | empty | optional regex for preview deployments |
| `RATE_LIMIT_PER_HOUR` | `0` (off) | units per client IP per hour; a simple question = 1, an agentic question = 4, a clarification = 3 |
| `DAILY_REQUEST_CAP` | `0` (off) | units per day across everyone: a hard stop for your API bill |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | off | optional tracing; prompts and passages are sent to LangSmith |
| `PORT` | `8000` | set by the platform |

Frontend: `VITE_API_URL` only.

## Security and cost notes
- **API keys stay on the server.** The browser never sees them.
- **Turn the limiters on for any public URL.** Without them anyone can run up your LLM bill. The limiter is in memory and per instance (fine for one instance); behind several instances use your platform's limiter or a shared store. The container runs uvicorn with `--proxy-headers` so the client IP comes from the platform's proxy header.
- **No authentication.** Anyone with the URL can ask questions and read `/docs`. Add auth if that matters.
- **Questions are stored** in the query log, and with LangSmith enabled they leave your server. Say so on a public demo.
- Keep `ABSTAIN_THRESHOLD`, `LLM_MAX_TOKENS` and the agent limits conservative on a public deployment: they bound the cost of each request.
- SQLite is single-instance. Scaling out needs Postgres for the checkpointer (supported) and for the query log (not wired up yet: `SQLITE_URL` expects SQLite).
