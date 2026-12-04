# Agentic API (Phase 10)

## POST /ask   `{question, mode: "simple"|"agentic", thread_id?, strategy, k, retrieval, rerank}`
`simple` streams `retrieval`, `token`*, `final` (no memory). `agentic` streams (SSE) and has per-thread memory:

| event | data | meaning |
|---|---|---|
| `node_start` | `{node, detail?}` | a graph node began (`detail` = the query for `retrieve`) |
| `node_end` | `{node, summary, ms}` | it finished: one row of the live timeline |
| `token` | `{text}` | answer text from `generate`. **Clear the answer box on every new `node_start` for `generate`**: after a failed grounding check the answer is written again |
| `interrupt` | `{thread_id, node, question, options[]}` | the agent paused to ask you; stream ends. Answer with `POST /ask/resume` |
| `final` | answer, citations, `passages` (kept, numbered like the citations), `dropped` (+reasons), route, search_query, retries, grounded, low_confidence, unsupported_sentences, trace, usage, thread_id, run_id, query_id | done |
| `error` | `{message}` | something failed |

The thread id is also returned in the `X-Thread-Id` response header. Omit `thread_id` to start a new conversation.

## POST /ask/resume   `{thread_id, choice}`
Continues a paused thread with the user's answer (409 if nothing is pending). Same event stream as above.

## GET /threads, GET /threads/{id}
Conversation list; one conversation with `messages`, finished `runs` and any `pending_clarification`.

## GET /runs/{run_id}/trace   (`run_id` = `<thread_id>:<checkpoint_id>`, from `final.run_id`)
Replay of one run from checkpoint history: `steps` = for each node what it added and the compact state after it, plus the `final` payload.

## GET /graph/mermaid
`{mermaid: "<text>"}`.

```bash
curl -N -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How do I enable CORS?","mode":"agentic"}'
python scripts/stream_client.py "how do I set it up?"      # interactive: answers clarifications in the terminal
```

## Memory, pause/resume and replay: how they work
The checkpointer saves the whole graph state after every step, keyed by `thread_id`.
* **Memory**: `messages` accumulates in the thread. Each new question carries only per-turn fields; reducer fields (`trace`, `documents`, `llm_calls`, `top_score`) are wrapped in `Reset` so they restart empty each turn.
* **Pause**: `interrupt()` stops the graph and stores the pending step. **Resume**: `Command(resume=choice)` re-enters that node from its first line (so `prepare_clarification`, which calls the LLM, is a separate node from `ask_clarification`, which only calls `interrupt`).
* **Replay**: every checkpoint of a turn shares a `turn_id`; walking them in order gives the state after each node.
* Clarifications happen only in interactive runs (`/ask`). Batch and evaluation runs (`run_agent`) never pause: an ambiguous message is simply searched.
