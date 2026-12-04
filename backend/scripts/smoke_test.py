"""Check a running deployment end to end.   python scripts/smoke_test.py https://your-api.onrender.com [--agentic]
Exit code 0 = every check passed."""
import argparse
import json
import sys

import httpx


def sse_final(resp: httpx.Response) -> dict | None:
    event, final = None, None
    for line in resp.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event in ("final", "error", "interrupt"):
            data = json.loads(line[5:].strip())
            if event == "error":
                raise RuntimeError(data.get("message", "error event"))
            final = {"event": event, **data}
    return final


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--agentic", action="store_true", help="also test agentic mode (uses ~5 LLM calls)")
    a = ap.parse_args()
    base, results = a.url.rstrip("/"), []

    def check(name, fn):
        try:
            detail = fn()
            results.append((name, True, detail or ""))
        except Exception as e:  # noqa: BLE001  a smoke test reports every failure, it does not stop at the first
            results.append((name, False, f"{e.__class__.__name__}: {e}"))

    with httpx.Client(base_url=base, timeout=120) as c:
        def health():
            d = c.get("/health").raise_for_status().json()
            assert d["status"] == "ok"
            return f"embedding={d['embedding']} agentic={d.get('agentic')}"

        def documents():
            d = c.get("/documents").raise_for_status().json()
            assert d["count"] == 20, f"expected 20 documents, got {d['count']}"
            assert all(x["chunks"]["A"] > 0 and x["chunks"]["B"] > 0 for x in d["documents"]), "index not built for some documents"
            return f"{d['count']} documents, {sum(x['chunks']['A'] for x in d['documents'])} A-chunks / {sum(x['chunks']['B'] for x in d['documents'])} B-chunks"

        def search():
            d = c.post("/search", json={"query": "How do I allow cross-origin requests?", "strategy": "B", "k": 3}).raise_for_status().json()
            assert d["results"] and "cors" in d["results"][0]["url"].lower(), f"top result was {d['results'][0]['url'] if d['results'] else None}"
            return f"top score {d['top_score']:.2f} -> {d['results'][0]['url']}"

        def ask_answer():
            with c.stream("POST", "/ask", json={"question": "How do I allow cross-origin requests?"}) as r:
                r.raise_for_status()
                f = sse_final(r)
            assert f and f["event"] == "final" and not f["abstained"] and f["citations"], f"no cited answer: {f}"
            return f"{len(f['citations'])} citation(s), {f['timings']['total_ms']:.0f} ms"

        def ask_abstain():
            with c.stream("POST", "/ask", json={"question": "How do I accept Stripe payments?"}) as r:
                r.raise_for_status()
                f = sse_final(r)
            assert f and f["abstained"], "an out-of-scope question was answered"
            return f"abstained ({f['abstain_reason']})"

        def eval_results():
            r = c.get("/eval/results")
            return "published results found" if r.status_code == 200 else f"no published results yet (HTTP {r.status_code}): fine before you run the evaluation"

        def cors_header():
            r = c.options("/search", headers={"Origin": "https://example.invalid", "Access-Control-Request-Method": "POST"})
            return f"preflight HTTP {r.status_code}; allow-origin={r.headers.get('access-control-allow-origin')!r} (should NOT be set for an origin you did not list)"

        for name, fn in [("health", health), ("documents indexed", documents), ("semantic search", search),
                         ("simple answer with citations", ask_answer), ("abstains on an unanswerable question", ask_abstain),
                         ("published evaluation", eval_results), ("CORS preflight", cors_header)]:
            check(name, fn)

        if a.agentic:
            def agentic():
                with c.stream("POST", "/ask", json={"question": "How do I allow cross-origin requests?", "mode": "agentic"}) as r:
                    r.raise_for_status()
                    f = sse_final(r)
                assert f and f["event"] == "final" and f["trace"], f"no agent trace: {f}"
                return f"{len(f['trace'])} steps, {f['retries']} rewrite(s), grounded={f['grounded']}"
            check("agentic answer", agentic)

    width = max(len(n) for n, _, _ in results)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
