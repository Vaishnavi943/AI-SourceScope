"""Try the agent from the terminal:  python scripts/ask_agent_cli.py "How do I enable CORS?" [--strategy B]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.graph.run import run_agent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--strategy", default="A", choices=["A", "B"])
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    f = run_agent(a.question, a.strategy, k=a.k)
    print("TIMELINE")
    for t in f["trace"]:
        print(f"  {t['ms']:>7.0f} ms  {t['node']:<16} {t['summary']}")
    print(f"\nroute={f['route']}  retries={f['retries']}  regenerations={f['regenerations']}  grounded={f['grounded']}  low_confidence={f['low_confidence']}")
    print(f"\n{f['answer']}\n")
    print("citations:", [(c['n'], c['url']) for c in f["citations"]], "| tokens:", f["usage"], "| total", f["timings"]["total_ms"], "ms")


if __name__ == "__main__":
    main()
