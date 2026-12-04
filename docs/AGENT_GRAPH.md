# Agentic mode: the LangGraph design

```mermaid
flowchart TD
  START([START]) --> route_question
  route_question -->|small_talk / off_topic| direct_reply
  route_question -->|follow_up + history| contextualize
  route_question -->|multi_part| decompose
  route_question -->|doc_question / ambiguous| retrieve
  contextualize --> retrieve
  decompose -->|one Send per sub-query, parallel| retrieve
  retrieve --> grade_documents
  grade_documents -->|enough relevant| generate
  grade_documents -->|too few, retries < MAX_REWRITES| rewrite_query
  grade_documents -->|too few, retries = MAX_REWRITES| abstain
  rewrite_query --> retrieve
  generate -->|model declined| finalize
  generate --> check_grounding
  check_grounding -->|grounded, or regenerations = MAX| finalize
  check_grounding -->|not grounded, regenerations < MAX| generate
  direct_reply --> finalize
  abstain --> finalize
  finalize --> END([END])
```
(`python scripts/export_graph.py` writes the compiler's own version to `docs/agent_graph.mmd`.)

## How state flows: one worked example
User asks **"How do I enable CORS?"** with the default limits (MAX_REWRITES=2, MAX_REGENERATIONS=1, MIN_RELEVANT=1).
Suppose the first search is weak.

| # | Node | Reads | Writes (partial update) |
|---|------|-------|------------------------|
| 0 | (initial_state) | | question, strategy=A, k=5, retries=0, regenerations=0, documents=[], trace=[] |
| 1 | route_question | question, messages | route=doc_question, search_query="How do I enable CORS?", standalone=same |
| edge | after_route | route | `Send("retrieve", {query, attempt:0, ...})` |
| 2 | retrieve | its Send payload only | documents += 5 chunks tagged attempt=0, top_score=0.46 |
| 3 | grade_documents | documents of attempt 0 | graded=5 chunks with relevant=false + reasons, context=[] |
| edge | grade_target | len(context)=0 < 1, retries 0 < 2 | -> rewrite_query |
| 4 | rewrite_query | question, search_query, grader reasons | search_query="CORSMiddleware allow_origins", retries=1 |
| edge | send_retrievals | search_query, retries | `Send("retrieve", {query:<new>, attempt:1})` |
| 5 | retrieve | payload | documents += 5 chunks tagged attempt=1 (attempt-0 chunks stay but are ignored) |
| 6 | grade_documents | only attempt-1 documents | graded, context=[2 relevant chunks renumbered 1, 2] |
| edge | grade_target | len(context)=2 >= 1 | -> generate |
| 7 | generate | standalone, context | answer="Add CORSMiddleware ... [1][2]", citations, regenerations=0 |
| 8 | check_grounding | context, answer | grounded=true |
| edge | grounding_target | grounded | -> finalize |
| 9 | finalize | question, answer | messages += [user, assistant] |

Every traced node also appended `{node, summary, ms}` to `trace` (the future UI timeline) and token counts to `llm_calls`.

## Why the loops cannot run forever
* Rewrite loop: `retries` is incremented only by `rewrite_query`; `grade_target` abstains when `retries >= MAX_REWRITES`.
* Regeneration loop: `regenerations` is incremented only by `generate` (when the previous verdict was "not grounded"); `grounding_target` stops at `MAX_REGENERATIONS` and `check_grounding` marks `low_confidence`.
* LangGraph's own `recursion_limit` (GRAPH_RECURSION_LIMIT=40) is a last-resort backstop.

## Decisions worth knowing
* Parallel `retrieve` tasks write only reducer keys (`documents`, `top_score`, `trace`), so they never conflict.
* `documents` is de-duplicated by (attempt, chunk_id), so one chunk found by two sub-queries is kept once with its best score.
* The grader runs once per round on all passages (one structured call, one verdict per passage) instead of one call per passage: same output, fewer calls.
* If the grader or verifier returns unusable JSON, the graph keeps the evidence / leaves the answer unverified and says so in the trace; it never crashes and never silently drops passages.
* `MIN_RELEVANT_CHUNKS` defaults to 1: with 500-character chunks one relevant passage is often the whole answer. Evaluate 2 in Phase 12 before using it.
* "ambiguous" questions are searched like normal ones for now; Phase 10 adds a clarification question (human-in-the-loop interrupt).
