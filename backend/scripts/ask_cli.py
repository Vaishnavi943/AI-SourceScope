"""Try the pipeline from the terminal:  python scripts/ask_cli.py "How do I enable CORS?" --strategy B -k 5"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.pipeline import ask_stream  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--strategy", default="A", choices=["A", "B"])
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    for ev in ask_stream(a.question, a.strategy, a.k):
        d = ev["data"]
        if ev["event"] == "retrieval":
            print(f"top score {d['top_score']:.2f} (threshold {d['threshold']:.2f}) -> {'ABSTAIN' if d['will_abstain'] else 'answering'}")
            for p in d["passages"]:
                print(f"  [{p['rank']}] {p['score']:.2f} {p['title']} > {p['section_heading']}")
            print()
        elif ev["event"] == "token":
            print(d["text"], end="", flush=True)
        else:
            if d["abstained"]:
                print(d["answer"], f"(reason: {d['abstain_reason']})")
            print("\n\ncitations:", [(c["n"], c["url"]) for c in d["citations"]], "invalid:", d["invalid_citations"])
            print("timings:", d["timings"], "usage:", d["usage"])


if __name__ == "__main__":
    main()
