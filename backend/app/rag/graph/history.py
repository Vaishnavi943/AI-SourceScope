"""Read saved runs back out of the checkpointer. Every graph step is a checkpoint; consecutive checkpoints with the same
`turn_id` form one run (one question and its answer, including a pause for clarification)."""
from app.rag.graph.run import to_final
from app.rag.graph.stream import checkpoint_id, thread_config


def parse_run_id(run_id: str) -> tuple[str, str]:
    thread_id, _, cid = run_id.rpartition(":")
    if not thread_id or not cid:
        raise ValueError("run_id must look like <thread_id>:<checkpoint_id>")
    return thread_id, cid


def compact_state(v: dict) -> dict:
    """The few fields worth showing at each replay step (full passages are in the final snapshot)."""
    return {"route": v.get("route"), "search_query": v.get("search_query"), "sub_queries": v.get("sub_queries") or [],
            "retries": v.get("retries", 0), "regenerations": v.get("regenerations", 0),
            "n_documents": len(v.get("documents") or []), "n_graded": len(v.get("graded") or []),
            "n_relevant": len(v.get("context") or []), "grounded": v.get("grounded"), "abstained": v.get("abstained", False),
            "clarified_with": v.get("clarified_with"), "answer": (v.get("answer") or "")[:300]}


async def _snapshots(graph, thread_id: str) -> list:
    return [s async for s in graph.aget_state_history(thread_config(thread_id))]   # newest first


async def list_runs(graph, thread_id: str) -> list[dict]:
    """Finished turns of a thread, newest first."""
    runs = []
    for s in await _snapshots(graph, thread_id):
        if s.next:      # still running or paused: not a finished run
            continue
        v = s.values
        runs.append({"run_id": f"{thread_id}:{checkpoint_id(s)}", "turn_id": v.get("turn_id"), "question": v.get("question"),
                     "abstained": v.get("abstained", False), "low_confidence": v.get("low_confidence", False),
                     "retries": v.get("retries", 0), "answer": (v.get("answer") or "")[:200]})
    return runs


async def build_trace(graph, run_id: str) -> dict | None:
    """Step-by-step replay of one run: what each node added and the compact state after it."""
    thread_id, cid = parse_run_id(run_id)
    snaps = await _snapshots(graph, thread_id)
    start = next((i for i, s in enumerate(snaps) if checkpoint_id(s) == cid), None)
    if start is None:
        return None
    turn = snaps[start].values.get("turn_id")
    chain = []                                   # collect this turn's checkpoints (newest -> oldest)
    for s in snaps[start:]:
        if s.values.get("turn_id") != turn:
            break
        chain.append(s)
    chain.reverse()                              # oldest -> newest
    steps, seen = [], 0
    for s in chain:
        trace = s.values.get("trace") or []
        if len(trace) > seen:
            steps.append({"checkpoint_id": checkpoint_id(s), "entries": trace[seen:], "state": compact_state(s.values)})
            seen = len(trace)
    last = snaps[start].values
    return {"run_id": run_id, "thread_id": thread_id, "turn_id": turn, "question": last.get("question"),
            "trace": last.get("trace") or [], "steps": steps, "final": to_final(last)}
