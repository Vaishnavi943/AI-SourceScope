"""Terminal client for the agentic API (needs the server running):
    python scripts/stream_client.py "How do I enable CORS?" [--url http://localhost:8000] [--thread my-thread]
Prints the live timeline and streamed answer; if the agent asks a clarifying question you answer it here."""
import argparse
import json
import sys

import httpx


def sse_events(resp):
    event, data = "message", []
    for line in resp.iter_lines():
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())


def run(client, path, body):
    """Returns ("final"|"interrupt"|"error", data)."""
    with client.stream("POST", path, json=body, timeout=None) as resp:
        if resp.status_code != 200:
            resp.read()
            sys.exit(f"HTTP {resp.status_code}: {resp.text}")
        for ev, d in sse_events(resp):
            if ev == "node_start":
                print(f"  ... {d['node']}" + (f"  ({d['detail']})" if d.get("detail") else ""), flush=True)
            elif ev == "node_end":
                print(f"  {d['ms']:>6.0f} ms  {d['node']:<20} {d['summary']}")
            elif ev == "token":
                print(d["text"], end="", flush=True)
            elif ev in ("final", "interrupt", "error"):
                return ev, d
    return "error", {"message": "stream ended"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--thread")
    a = ap.parse_args()
    with httpx.Client(base_url=a.url) as c:
        kind, d = run(c, "/ask", {"question": a.question, "mode": "agentic", "thread_id": a.thread})
        while kind == "interrupt":
            print(f"\n\n? {d['question']}")
            for i, o in enumerate(d["options"], 1):
                print(f"  {i}. {o}")
            raw = input("Your choice (number or free text): ").strip()
            choice = d["options"][int(raw) - 1] if raw.isdigit() and 0 < int(raw) <= len(d["options"]) else raw
            kind, d = run(c, "/ask/resume", {"thread_id": d["thread_id"], "choice": choice})
        if kind == "error":
            sys.exit(d["message"])
        print(f"\n\nanswer: {d['answer']}\ncitations: {[(x['n'], x['url']) for x in d['citations']]}")
        print(f"thread={d['thread_id']} run={d['run_id']} retries={d['retries']} grounded={d['grounded']} low_confidence={d['low_confidence']}")


if __name__ == "__main__":
    main()
