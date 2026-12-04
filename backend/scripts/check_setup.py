"""Diagnose a local setup and say how to fix each problem.   Run from backend/:   python scripts/check_setup.py"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def run_checks(settings, base_dir: Path, llm_status, python_version=sys.version_info) -> list[tuple[str, str, str]]:
    """Returns [(status, what, how to fix)]. Pure apart from reading files, so it is unit-tested."""
    out = []
    add = lambda status, what, fix="": out.append((status, what, fix))  # noqa: E731

    add(OK if python_version >= (3, 11) else FAIL, f"Python {python_version[0]}.{python_version[1]}", "Install Python 3.11 or newer.")

    add(OK if (base_dir / ".env").exists() else WARN, ".env file", "Copy .env.example to .env (cp .env.example .env) and add your API key.")

    st = llm_status()
    if st["configured"]:
        add(OK, f"Answer model: {st['provider']} / {st['model']} (key is set)")
    else:
        add(FAIL, f"Answer model not configured: {st['problem']}",
            "Edit backend/.env, then RESTART the backend (Ctrl+C, then: uvicorn app.main:app --reload). /search works without it; answers do not.")

    raw = sorted(settings.raw_dir.glob("*.md")) if settings.raw_dir.exists() else []
    add(OK if len(raw) == 20 else FAIL, f"Cached documentation pages: {len(raw)} of 20", "Run: python scripts/fetch_docs.py")

    for s in ("A", "B"):
        f = settings.chunks_dir / f"chunks_{s}.jsonl"
        n = sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
        add(OK if n else FAIL, f"Chunks for strategy {s}: {n}", "Run: python scripts/build_index.py --strategy all")

    try:
        from app.rag.vectorstore import get_collection
        for s in ("A", "B"):
            try:
                n = get_collection(s).count()
                add(OK if n else FAIL, f"Vector index docs_{s}: {n} vectors", "Run: python scripts/build_index.py --strategy all")
            except Exception as e:  # noqa: BLE001
                add(FAIL, f"Vector index docs_{s}: {str(e).splitlines()[0][:110]}", "Run: python scripts/build_index.py --strategy all")
    except ImportError:
        add(FAIL, "chromadb is not installed", "Activate the virtual environment and run: pip install -r requirements.txt")
    return out


def api_check(url: str = "http://localhost:8000/health"):
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    try:
        from app.config import BASE_DIR, settings
        from app.rag.generator import llm_status
    except ImportError as e:
        print(f"FAIL  Python packages missing ({e}).\n      Activate the virtual environment, then: pip install -r requirements.txt")
        return 1
    results = run_checks(settings, BASE_DIR, llm_status)
    for status, what, fix in results:
        print(f"[{status}] {what}")
        if status != OK and fix:
            print(f"        -> {fix}")
    h = api_check()
    print(f"[{OK if h else WARN}] Backend running at http://localhost:8000: " + (f"yes (agentic mode: {h.get('agentic')})" if h else "no (start it with: uvicorn app.main:app --reload)"))
    failed = [r for r in results if r[0] == FAIL]
    print("\nEverything needed is in place." if not failed else f"\n{len(failed)} problem(s) to fix (see the arrows above).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
