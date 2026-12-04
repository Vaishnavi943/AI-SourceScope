"""Run from backend/:  python scripts/fetch_docs.py [--force]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ingest.loader import ingest_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    rows = ingest_all(force=ap.parse_args().force)

    print(f"\n{'doc_id':<20} {'title':<38} {'chars':>8} {'heads':>6}  status")
    print("-" * 88)
    for r in rows:
        print(f"{r['doc_id']:<20} {r['title'][:36]:<38} {r['n_chars']:>8} {len(r['headings']):>6}  {r['status']}")
    ok = [r for r in rows if not r["status"].startswith("FAILED")]
    print(f"\n{len(ok)}/{len(rows)} docs ready, {sum(r['n_chars'] for r in ok):,} characters total")
    if len(ok) < len(rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
