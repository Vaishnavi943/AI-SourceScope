"""Fetch each doc page once, strip chrome, convert to Markdown, cache to disk.

Cached output (reproducible, re-runs skip downloads):
  data/raw/<doc_id>.md    cleaned Markdown
  data/raw/<doc_id>.json  metadata: doc_id, title, url, n_chars, headings[{level,text,id}]
"""
import json
import re
import time
from pathlib import Path

import requests
import yaml
from bs4 import BeautifulSoup
from markdownify import markdownify as to_md

from app.config import settings

HEADERS = {"User-Agent": "SourceScope-student-project/0.1 (educational RAG project)"}
# CSS selectors for page chrome we never want in chunks
JUNK_SELECTORS = [
    "nav", "footer", "header", "script", "style", "aside",
    ".md-sidebar", ".md-header", ".md-footer", ".md-tabs",
    ".md-source-file", ".md-clipboard", "button", ".headerlink",
    ".md-content__button", "form", ".md-search",
]


# Site-wide notices the documentation puts at the top of pages (not documentation content). They pollute the first chunk
# of every page and pull unrelated questions towards it, so they are removed.
BOILERPLATE_MARKERS = ("ai coding agent", "official fastapi skill")


def _is_boilerplate(text: str) -> bool:
    t = " ".join(text.lower().split())
    return any(m in t for m in BOILERPLATE_MARKERS)


def strip_boilerplate(md: str) -> str:
    """Markdown-level safety net: drop whole paragraphs that are the notice (its title line and its body)."""
    paras = re.split(r"\n\s*\n", md)
    kept = [p for p in paras if not (_is_boilerplate(p) and len(p) < 400)]   # short paragraphs only: never delete real content
    return "\n\n".join(kept)


def load_sources(path: Path | None = None) -> list[dict]:
    with open(path or settings.sources_file, encoding="utf-8") as f:
        return yaml.safe_load(f)["sources"]


def fetch_html(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text


def clean_to_markdown(html: str) -> tuple[str, list[dict]]:
    """Return (markdown, headings). Headings keep their HTML id for URL anchors."""
    soup = BeautifulSoup(html, "html.parser")
    # mkdocs-material keeps the article here; fall back to <main>/<body>
    root = (
        soup.select_one("article.md-content__inner")
        or soup.select_one("main")
        or soup.body
        or soup
    )
    for sel in JUNK_SELECTORS:
        for el in root.select(sel):
            el.decompose()
    # Admonition boxes / collapsibles that are the site notice (other tips and warnings are real content and stay)
    for el in root.select(".admonition, details"):
        if _is_boilerplate(el.get_text(" ", strip=True)) and len(el.get_text(strip=True)) < 400:
            el.decompose()

    headings = []
    for h in root.find_all(re.compile(r"^h[1-6]$")):
        text = h.get_text(" ", strip=True)
        if text:
            headings.append({"level": int(h.name[1]), "text": text, "id": h.get("id", "")})

    # Protect code blocks from markdown escaping: swap for placeholders, restore after.
    codes = []
    for pre in root.find_all("pre"):
        codes.append(pre.get_text().rstrip("\n"))
        pre.replace_with(soup.new_string(f"\n\n@@CODE{len(codes) - 1}@@\n\n"))

    md = to_md(str(root), heading_style="ATX", bullets="-")
    for i, code in enumerate(codes):
        md = md.replace(f"@@CODE{i}@@", f"```\n{code}\n```")
    md = strip_boilerplate(md)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md, headings


def ingest_all(force: bool = False) -> list[dict]:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in load_sources():
        md_path = settings.raw_dir / f"{src['doc_id']}.md"
        meta_path = settings.raw_dir / f"{src['doc_id']}.json"
        if md_path.exists() and meta_path.exists() and not force:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["status"] = "cached"
        else:
            try:
                html = fetch_html(src["url"])
                md, headings = clean_to_markdown(html)
                md_path.write_text(md, encoding="utf-8")
                meta = {**src, "n_chars": len(md), "headings": headings, "status": "fetched"}
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                time.sleep(settings.request_delay_seconds)  # be polite to the server
            except Exception as e:  # keep going; report at the end
                meta = {**src, "n_chars": 0, "headings": [], "status": f"FAILED: {e.__class__.__name__}"}
        rows.append(meta)
    return rows
