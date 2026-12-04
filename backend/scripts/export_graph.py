"""Write the compiled graph as Mermaid text (needs langgraph installed):  python scripts/export_graph.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.graph.build import build_graph  # noqa: E402
from app.rag.graph.llm import Deps  # noqa: E402

out = Path(__file__).resolve().parents[2] / "docs" / "agent_graph.mmd"
out.parent.mkdir(exist_ok=True)
text = build_graph(Deps(search=lambda *a, **k: {}, complete=lambda *a, **k: ("", None))).get_graph().draw_mermaid()
out.write_text(text, encoding="utf-8")
print(f"Wrote {out}\n\n{text}")
