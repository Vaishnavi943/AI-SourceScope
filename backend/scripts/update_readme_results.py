"""Copy the headline results table from docs/RESULTS.md into README.md (between the RESULTS markers).
The numbers are never typed by hand: run the evaluation, then run this.   python scripts/update_readme_results.py"""
import sys
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
ROOT = Path(__file__).resolve().parents[2]


def extract_section(md: str, heading: str = "## Headline results") -> str | None:
    """The lines under `heading`, up to the next heading of any level (the table, without its sub-sections)."""
    lines = md.splitlines()
    try:
        i = lines.index(heading)
    except ValueError:
        return None
    out = []
    for line in lines[i + 1:]:
        if line.startswith("#"):
            break
        out.append(line)
    return "\n".join(out).strip() or None


def build_block(results_md: str) -> str:
    table = extract_section(results_md)
    if table is None:
        raise ValueError("docs/RESULTS.md has no '## Headline results' section. Run: python eval/run_answer_eval.py analyze")
    note = "> **Provisional**: some labels are LLM-judged or missing; do not quote these numbers yet.\n\n" if "PROVISIONAL" in results_md else ""
    return f"{note}{table}\n\nFull tables, failure analysis and per-question results: [docs/RESULTS.md](docs/RESULTS.md)."


def replace_between(readme: str, block: str) -> str:
    if START not in readme or END not in readme:
        raise ValueError(f"README.md needs the markers {START} and {END}")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{block}\n{END}{tail}"


def main() -> None:
    results, readme = ROOT / "docs" / "RESULTS.md", ROOT / "README.md"
    if not results.exists():
        sys.exit("docs/RESULTS.md not found. Run the evaluation first: python eval/run_answer_eval.py analyze")
    try:
        readme.write_text(replace_between(readme.read_text(encoding="utf-8"), build_block(results.read_text(encoding="utf-8"))), encoding="utf-8")
    except ValueError as e:
        sys.exit(str(e))
    print("README.md updated from docs/RESULTS.md")


if __name__ == "__main__":
    main()
