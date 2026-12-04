"""Map character positions in a Markdown doc to the heading they sit under.

Why: each chunk should record its section heading and an anchor id so citations can
link to url#section. Headings inside fenced code blocks (e.g. '# comment') are ignored.
"""
import bisect
import re

FENCE = re.compile(r"^\s*(```|~~~)")
HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


class SectionIndex:
    def __init__(self, md: str, meta_headings: list[dict]):
        self.starts: list[int] = []
        self.items: list[tuple[str, str]] = []  # (heading text, html id)
        pos, in_code, j = 0, False, 0
        for line in md.splitlines(keepends=True):
            if FENCE.match(line):
                in_code = not in_code
            elif not in_code:
                m = HEAD.match(line.rstrip("\r\n"))
                if m:
                    text = m.group(2).strip()
                    hid = ""
                    # headings appear in the same order in md and in the saved metadata
                    for k in range(j, len(meta_headings)):
                        if _norm(meta_headings[k]["text"]) == _norm(text):
                            hid, j = meta_headings[k].get("id", ""), k + 1
                            break
                    self.starts.append(pos)
                    self.items.append((text, hid))
            pos += len(line)

    def at(self, char_start: int) -> tuple[str, str]:
        """Heading (text, id) in effect at a character offset."""
        i = bisect.bisect_right(self.starts, char_start) - 1
        return self.items[i] if i >= 0 else ("", "")

    def lookup(self, text: str, near: int = 0) -> tuple[str, str]:
        """Find a heading by its text, preferring the first one at/after `near`."""
        n, fallback = _norm(text), ("", "")
        for start, (t, hid) in zip(self.starts, self.items):
            if _norm(t) == n:
                if start >= near:
                    return t, hid
                fallback = fallback if fallback != ("", "") else (t, hid)
        return fallback


def with_anchor(url: str, heading_id: str) -> str:
    return f"{url}#{heading_id}" if heading_id else url
