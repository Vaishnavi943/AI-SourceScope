import pytest

pytest.importorskip("bs4")
pytest.importorskip("markdownify")
from app.ingest.loader import clean_to_markdown, strip_boilerplate  # noqa: E402

PAGE = """<body><nav>menu</nav><article class="md-content__inner">
<h1 id="background-tasks">Background Tasks<a class="headerlink">&para;</a></h1>
%s
<p>You can define background tasks to be run after returning a response.</p>
<div class="admonition tip"><p class="admonition-title">Tip</p><p>Use <code>BackgroundTasks</code> for small jobs.</p></div>
<h2 id="using">Using BackgroundTasks</h2><p>Declare a parameter of type BackgroundTasks.</p>
</article><footer>f</footer></body>"""

NOTICE_ADMONITION = ('<div class="admonition tip"><p class="admonition-title">AI coding agents</p>'
                     '<p>Use the official FastAPI skill for your installed version of FastAPI.</p></div>')
NOTICE_PLAIN = "<p>AI coding agents</p><p>Use the official FastAPI skill for your installed version of FastAPI.</p>"


def test_site_notice_is_removed_but_real_tips_stay():
    for notice in (NOTICE_ADMONITION, NOTICE_PLAIN):                  # the notice may arrive as an admonition box or as plain paragraphs
        md, heads = clean_to_markdown(PAGE % notice)
        assert "AI coding agents" not in md and "FastAPI skill" not in md
        assert "You can define background tasks" in md and "Use `BackgroundTasks` for small jobs." in md      # an ordinary tip is kept
        assert md.startswith("# Background Tasks\n\nYou can define")                                          # the first chunk is real content now
        assert [h["text"] for h in heads] == ["Background Tasks", "Using BackgroundTasks"]


def test_page_without_the_notice_is_unchanged():
    with_notice, _ = clean_to_markdown(PAGE % NOTICE_ADMONITION)
    without, _ = clean_to_markdown(PAGE % "")
    assert with_notice == without


def test_strip_boilerplate_never_removes_long_real_paragraphs():
    long_real = "Our guide to AI coding agents and the official FastAPI skill is long. " * 12       # > 400 chars: real prose
    assert strip_boilerplate(long_real) == long_real
    assert strip_boilerplate("keep me\n\nAI coding agents\n\nUse the official FastAPI skill.\n\nkeep me too") == "keep me\n\nkeep me too"
