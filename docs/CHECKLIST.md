# Final checklist: how to verify each item

| Item | Where / how to check |
|---|---|
| 20 docs cached, reproducible | `backend/data/raw` has 20 `.md` + `.json`, committed; `python scripts/fetch_docs.py` prints 20/20 |
| 30 questions frozen before tuning (10 unanswerable) | `backend/eval/questions.json` + `questions.sha256` committed; the eval scripts refuse to run if the file changed |
| Search works and is evaluated before generation | `/search` page; `eval/results/*_retrieval_*.json` |
| Passages always visible, citations clickable | `/ask`: chips highlight passages, titles open the source URL |
| Abstain response works on unanswerable questions | ask *How do I accept Stripe payments?*; the correct-abstention rate in `docs/RESULTS.md` |
| Retrieval and answer quality measured separately | "Retrieval" and "Answer quality" sections of `/eval` and `docs/RESULTS.md` |
| Chunking A vs B compared on identical questions | headline table columns Simple-A / Simple-B |
| LangGraph agentic mode with router, grader, rewrite loop, grounding check, hard limits | `docs/AGENT_GRAPH.md`; `tests/test_graph_*.py`; limits in `config.py` |
| Thread memory + clarification interrupt via the checkpointer | `tests/test_graph_stream.py`; try `scripts/stream_client.py "how do I set it up?"` |
| Live agent timeline and graph visualizer in the UI | `/ask` → Agentic → Show graph / Replay |
| Simple-A vs Simple-B vs Agentic on the same 30 questions (latency/cost included) | "Does the agent help?" section of `/eval` |
| Real results published, including failures | `docs/RESULTS.md`, `/eval`, README results table (`scripts/update_readme_results.py`) |
| Deployed live link + GitHub repo + demo video | `docs/DEPLOY.md`, `scripts/smoke_test.py`, `docs/DEMO_SCRIPT.md` |
