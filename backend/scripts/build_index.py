"""Run from backend/:  python scripts/build_index.py --strategy A|B|all"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.ingest.chunkers import STRATEGIES, chunk_all, load_documents, save_chunks_jsonl  # noqa: E402


def build(strategy: str, docs: list[dict], embedder) -> dict:
    from app.rag.vectorstore import add_chunks, reset_collection
    t0 = time.time()
    chunks = chunk_all(docs, strategy)
    save_chunks_jsonl(chunks, strategy)
    rows = [c.to_dict() for c in chunks]
    print(f"[{strategy}] {len(rows)} chunks -> embedding with {settings.embedding_id} ...")
    vectors = embedder.embed_documents([r["text"] for r in rows])
    add_chunks(reset_collection(strategy), rows, vectors)
    lens = [len(r["text"]) for r in rows]
    return {
        "strategy": strategy, "chunks": len(rows), "avg": statistics.mean(lens),
        "median": statistics.median(lens), "min": min(lens), "max": max(lens),
        "no_anchor": sum(1 for r in rows if "#" not in r["url"]),
        "secs": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="all", choices=["A", "B", "all", "a", "b"])
    ap.add_argument("--chunk-only", action="store_true", help="chunk + save jsonl, skip embedding/Chroma")
    args = ap.parse_args()
    strategies = STRATEGIES if args.strategy.lower() == "all" else (args.strategy.upper(),)
    docs = load_documents()

    if args.chunk_only:
        stats = []
        for s in strategies:
            ch = chunk_all(docs, s)
            save_chunks_jsonl(ch, s)
            lens = [len(c.text) for c in ch]
            stats.append({"strategy": s, "chunks": len(ch), "avg": statistics.mean(lens),
                          "median": statistics.median(lens), "min": min(lens), "max": max(lens),
                          "no_anchor": sum(1 for c in ch if "#" not in c.url), "secs": 0.0})
    else:
        from app.rag.embeddings import get_embedder
        embedder = get_embedder()
        stats = [build(s, docs, embedder) for s in strategies]

    print(f"\n{'strategy':<9}{'chunks':>8}{'avg len':>9}{'median':>8}{'min':>6}{'max':>6}{'no #anchor':>12}{'secs':>7}")
    print("-" * 65)
    for s in stats:
        print(f"{s['strategy']:<9}{s['chunks']:>8}{s['avg']:>9.0f}{s['median']:>8.0f}{s['min']:>6}{s['max']:>6}"
              f"{s['no_anchor']:>12}{s['secs']:>7.1f}")


if __name__ == "__main__":
    main()
