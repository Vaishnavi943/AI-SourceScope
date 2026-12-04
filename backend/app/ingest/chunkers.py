"""Two chunking strategies. Every chunk carries the metadata needed for citations.

A: RecursiveCharacterTextSplitter(500 chars, 50 overlap)  - small, precise chunks.
B: split by Markdown headings (#, ##, ###), then recursive split to ~1000/150 - larger,
   section-aware chunks.

The recursive splitter tries to break at paragraphs, then lines, then sentences/words,
so chunks stay readable. Overlap repeats a little text at each boundary so a fact that
straddles two chunks still appears whole in at least one.
"""
import json
from dataclasses import dataclass, asdict

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.config import settings
from app.ingest.loader import load_sources
from app.ingest.sections import SectionIndex, with_anchor

MIN_CHUNK_CHARS = 20  # drop trivial fragments (stray punctuation, empty headings)
STRATEGIES = ("A", "B")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str              # includes #anchor when the section has an id
    section_heading: str
    section_path: str     # e.g. "Path Parameters > Order matters"
    strategy: str
    chunk_index: int
    char_start: int       # offset in the cached .md; -1 if it could not be located
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def load_documents() -> list[dict]:
    """Read cached docs (run scripts/fetch_docs.py first)."""
    docs = []
    for src in load_sources():
        md_path = settings.raw_dir / f"{src['doc_id']}.md"
        meta_path = settings.raw_dir / f"{src['doc_id']}.json"
        if not md_path.exists():
            raise FileNotFoundError(f"{md_path} missing - run: python scripts/fetch_docs.py")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        docs.append({**meta, "text": md_path.read_text(encoding="utf-8")})
    return docs


def chunk_a(doc: dict) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, add_start_index=True)
    sections = SectionIndex(doc["text"], doc.get("headings", []))
    chunks = []
    for piece in splitter.create_documents([doc["text"]]):
        text = piece.page_content.strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue
        start = piece.metadata.get("start_index", -1)
        heading, hid = sections.at(max(start, 0))
        chunks.append(Chunk(
            chunk_id=f"A-{doc['doc_id']}-{len(chunks):04d}", doc_id=doc["doc_id"], title=doc["title"],
            url=with_anchor(doc["url"], hid), section_heading=heading or doc["title"],
            section_path=heading or doc["title"], strategy="A", chunk_index=len(chunks),
            char_start=start, text=text,
        ))
    return chunks


def chunk_b(doc: dict) -> list[Chunk]:
    header_split = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
    )
    recursive = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    sections = SectionIndex(doc["text"], doc.get("headings", []))
    md = doc["text"]
    chunks, cursor = [], 0
    for section in header_split.split_text(md):
        path = [section.metadata[k] for k in ("h1", "h2", "h3") if k in section.metadata]
        heading = path[-1] if path else doc["title"]
        for piece in recursive.split_text(section.page_content):
            text = piece.strip()
            if len(text) < MIN_CHUNK_CHARS:
                continue
            # The header splitter rewrites line breaks, so locate the chunk by its first line.
            probe = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:80]
            found = md.find(probe, cursor) if probe else -1
            if found >= 0:
                cursor = found + 1  # monotonic: chunks come out in document order
            _, hid = sections.lookup(heading, near=max(cursor - 1, 0)) if path else ("", "")
            chunks.append(Chunk(
                chunk_id=f"B-{doc['doc_id']}-{len(chunks):04d}", doc_id=doc["doc_id"], title=doc["title"],
                url=with_anchor(doc["url"], hid), section_heading=heading,
                section_path=" > ".join(path) if path else doc["title"], strategy="B",
                chunk_index=len(chunks), char_start=found, text=text,
            ))
    return chunks


def chunk_document(doc: dict, strategy: str) -> list[Chunk]:
    strategy = strategy.upper()
    if strategy == "A":
        return chunk_a(doc)
    if strategy == "B":
        return chunk_b(doc)
    raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}")


def chunk_all(docs: list[dict], strategy: str) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, strategy))
    return out


def save_chunks_jsonl(chunks: list[Chunk], strategy: str) -> None:
    """Saved for the Library page, BM25 hybrid search and tests (no re-chunking needed)."""
    settings.chunks_dir.mkdir(parents=True, exist_ok=True)
    path = settings.chunks_dir / f"chunks_{strategy.upper()}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
