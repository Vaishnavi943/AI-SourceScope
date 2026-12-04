import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("update_readme_results", Path(__file__).resolve().parents[1] / "scripts" / "update_readme_results.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

RESULTS = """# Results

- Run: x

## Headline results

| Metric | Simple-A | Agentic-B |
|---|---|---|
| Accuracy | 80.0% | 85.0% |

### Label distribution

| correct | 1 | 2 |

## Retrieval
"""
README = f"# Title\n\ntext\n\n{mod.START}\nold numbers\n{mod.END}\n\nmore text\n"


def test_extract_stops_at_the_next_heading():
    t = mod.extract_section(RESULTS)
    assert t.startswith("| Metric") and "80.0%" in t and "Label distribution" not in t and "correct" not in t
    assert mod.extract_section("# nothing here") is None


def test_block_is_marked_provisional_when_results_are():
    assert "Provisional" not in mod.build_block(RESULTS)
    block = mod.build_block("> **PROVISIONAL.** x\n\n" + RESULTS)
    assert block.startswith("> **Provisional**") and "docs/RESULTS.md" in block
    with pytest.raises(ValueError):
        mod.build_block("no headline here")


def test_replace_between_markers_keeps_the_rest():
    out = mod.replace_between(README, "NEW TABLE")
    assert "NEW TABLE" in out and "old numbers" not in out and out.startswith("# Title") and out.endswith("more text\n")
    assert mod.replace_between(out, "NEWER").count(mod.START) == 1             # idempotent: markers survive
    with pytest.raises(ValueError):
        mod.replace_between("no markers", "x")
