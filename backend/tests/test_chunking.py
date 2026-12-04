import pytest
from app.ingest.sections import SectionIndex, with_anchor

MD = """# Title

Intro text here.

## First part

```python
# not a heading
x = 1
```

Body of the first part.

## Second part

Body two.
"""
HEADS = [{"level": 1, "text": "Title", "id": "title"},
         {"level": 2, "text": "First part", "id": "first-part"},
         {"level": 2, "text": "Second part", "id": "second-part"}]


def test_section_index_ignores_code_fences_and_maps_ids():
    s = SectionIndex(MD, HEADS)
    assert [t for t, _ in s.items] == ["Title", "First part", "Second part"]
    assert s.at(MD.index("x = 1")) == ("First part", "first-part")
    assert s.at(MD.index("Body two")) == ("Second part", "second-part")
    assert s.at(0) == ("Title", "title")


def test_anchor():
    assert with_anchor("https://x/y/", "abc") == "https://x/y/#abc"
    assert with_anchor("https://x/y/", "") == "https://x/y/"


def _doc():
    return {"doc_id": "d", "title": "T", "url": "https://x/y/", "text": MD * 12, "headings": HEADS}


def test_strategy_a_metadata_and_size():
    pytest.importorskip("langchain_text_splitters")
    from app.ingest.chunkers import chunk_a
    chunks = chunk_a(_doc())
    assert chunks and all(len(c.text) <= 500 for c in chunks)
    assert all(c.strategy == "A" and c.chunk_id.startswith("A-d-") for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_strategy_b_keeps_sections():
    pytest.importorskip("langchain_text_splitters")
    from app.ingest.chunkers import chunk_b
    chunks = chunk_b(_doc())
    assert chunks and all(len(c.text) <= 1000 for c in chunks)
    assert {c.section_heading for c in chunks} <= {"Title", "First part", "Second part"}


# ---------- chunkers on a realistic multi-section document ----------
def _long_doc():
    words = " ".join(["lorem ipsum dolor sit amet consectetur"] * 40)             # ~1,500 characters per body
    md = "# First\n\n%s\n\n## Second\n\n%s\n\n## Third\n\n%s\n" % (words, words, words)
    heads = [{"level": 1, "text": "First", "id": "first"}, {"level": 2, "text": "Second", "id": "second"}, {"level": 2, "text": "Third", "id": "third"}]
    return {"doc_id": "d", "title": "T", "url": "https://x/y/", "text": md, "headings": heads}


def test_strategy_a_chunks_know_their_section_and_anchor():
    pytest.importorskip("langchain_text_splitters")
    from app.ingest.chunkers import chunk_a
    chunks = chunk_a(_long_doc())
    assert len(chunks) > 3 and [c.chunk_index for c in chunks] == list(range(len(chunks)))
    ids = {"First": "first", "Second": "second", "Third": "third"}
    for c in chunks:
        assert c.url == f"https://x/y/#{ids[c.section_heading]}"
    assert [c.char_start for c in chunks] == sorted(c.char_start for c in chunks)         # in document order
    assert {c.section_heading for c in chunks} == {"First", "Second", "Third"}


def test_strategy_b_never_mixes_sections_and_is_larger_than_a():
    pytest.importorskip("langchain_text_splitters")
    from app.ingest.chunkers import chunk_a, chunk_b
    doc = _long_doc()
    b = chunk_b(doc)
    for c in b:
        assert len(c.text) <= 1000 and c.section_heading in ("First", "Second", "Third")
        assert not ("## Second" in c.text and "## Third" in c.text)                       # headings split sections apart
        assert c.url.endswith("#" + c.section_heading.lower())
    assert sum(len(c.text) for c in b) / len(b) > sum(len(c.text) for c in chunk_a(doc)) / len(chunk_a(doc))


def test_tiny_fragments_are_dropped():
    pytest.importorskip("langchain_text_splitters")
    from app.ingest.chunkers import MIN_CHUNK_CHARS, chunk_a, chunk_b
    doc = {"doc_id": "d", "title": "T", "url": "u", "text": "# A\n\nok\n\n## B\n\n" + "real content " * 10, "headings": []}
    for fn in (chunk_a, chunk_b):
        assert all(len(c.text) >= MIN_CHUNK_CHARS for c in fn(doc))


def test_unknown_strategy_is_rejected():
    pytest.importorskip("langchain_text_splitters")
    from app.ingest.chunkers import chunk_document
    with pytest.raises(ValueError):
        chunk_document(_long_doc(), "C")
