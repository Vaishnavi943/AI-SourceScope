# 2-3 minute demo video: script

Record at 1080p. Have the three questions typed in a notes file. Use a real failure from your own evaluation, not a staged one.

| Time | Show | Say |
|---|---|---|
| 0:00 | Landing page | "SourceScope answers questions about the FastAPI docs and shows the evidence for every answer." |
| 0:15 | /ask (Simple): *How do I allow cross-origin requests?* | Point at the streaming answer, click `[1]`: the passage is highlighted, click the title: the real page opens. "Every claim maps to a passage." |
| 0:50 | /ask: an unanswerable question (e.g. *How do I accept Stripe payments?*) | "When the documents don't contain the answer it says so, and still shows the closest passages." Mention the two layers (score cut-off, prompt). |
| 1:15 | /eval: open one **failure** from your results and expand it | "This answer was wrong. The passages show why: the right passage was never retrieved (or it was retrieved and misread)." Name the tag (retrieval / grader / generation). |
| 1:50 | /ask in **Agentic** mode: a vague question (*how do I set it up?*) | Show the live timeline, the clarification card, pick an option, the run continues. Open the graph: "the path it took". |
| 2:25 | /eval headline table | Quote the real numbers, including what the agent costs in latency and tokens, and whether it beat simple RAG. Say what did **not** help. |
| 2:45 | Close | Link to the repo and live demo. |
