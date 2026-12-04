from types import SimpleNamespace

from app.config import settings
from app.rag import generator


def with_settings(**kw):
    old = {k: getattr(settings, k) for k in kw}
    for k, v in kw.items():
        setattr(settings, k, v)
    return old


def restore(old):
    for k, v in old.items():
        setattr(settings, k, v)


def test_missing_key_is_reported_with_the_variable_to_set():
    old = with_settings(llm_provider="claude", anthropic_api_key="", llm_model="m")
    try:
        st = generator.llm_status()
        assert st == {"provider": "claude", "model": "m", "configured": False, "problem": "ANTHROPIC_API_KEY is not set"}
        hint = generator.llm_hint()
        assert "ANTHROPIC_API_KEY is not set" in hint and "backend/.env" in hint and "restart" in hint.lower()
    finally:
        restore(old)


def test_each_provider_checks_its_own_key_and_never_leaks_it():
    old = with_settings(llm_provider="openai", openai_api_key="sk-secret", anthropic_api_key="", groq_api_key="")
    try:
        st = generator.llm_status()
        assert st["configured"] and st["problem"] is None and "sk-secret" not in str(st)
        settings.llm_provider = "groq"
        assert generator.llm_status()["problem"] == "GROQ_API_KEY is not set"
        settings.llm_provider = "gemini"
        st = generator.llm_status()
        assert not st["configured"] and "not supported" in st["problem"]
        settings.llm_provider = "CLAUDE"                       # case-insensitive, like the generator itself
        settings.anthropic_api_key = "k"
        assert generator.llm_status()["configured"]
    finally:
        restore(old)


def test_stream_completion_raises_a_config_error_not_a_crash():
    old = with_settings(llm_provider="claude", anthropic_api_key="")
    try:
        try:
            list(generator.stream_completion("s", "u"))
        except generator.LLMConfigError as e:
            assert "ANTHROPIC_API_KEY" in str(e)
        else:
            raise AssertionError("expected LLMConfigError")
    finally:
        restore(old)


def test_check_setup_reports_each_problem_with_a_fix(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("cs", Path(__file__).resolve().parents[1] / "scripts" / "check_setup.py")
    cs = importlib.util.module_from_spec(spec); spec.loader.exec_module(cs)
    raw, chunks = tmp_path / "raw", tmp_path / "chunks"
    raw.mkdir(); chunks.mkdir()
    for i in range(19):
        (raw / f"d{i}.md").write_text("x")
    (chunks / "chunks_A.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    cfg = SimpleNamespace(raw_dir=raw, chunks_dir=chunks)
    res = cs.run_checks(cfg, tmp_path, lambda: {"configured": False, "problem": "ANTHROPIC_API_KEY is not set", "provider": "claude", "model": "m"}, (3, 11, 0))
    by = {what.split(":")[0]: (status, fix) for status, what, fix in res}
    assert by["Python 3.11"][0] == cs.OK and by[".env file"][0] == cs.WARN
    assert by["Answer model not configured"][0] == cs.FAIL and "RESTART" in by["Answer model not configured"][1]
    assert by["Cached documentation pages"][0] == cs.FAIL and "fetch_docs.py" in by["Cached documentation pages"][1]   # 19 of 20
    assert by["Chunks for strategy A"][0] == cs.OK and by["Chunks for strategy B"][0] == cs.FAIL
    (tmp_path / ".env").write_text("x")
    ok = cs.run_checks(cfg, tmp_path, lambda: {"configured": True, "problem": None, "provider": "claude", "model": "m"}, (3, 12, 0))
    assert [s for s, w, f in ok if "Answer model" in w] == [cs.OK] and [s for s, w, f in ok if w == ".env file"] == [cs.OK]
    old = cs.run_checks(cfg, tmp_path, lambda: {"configured": True, "problem": None, "provider": "x", "model": "m"}, (3, 9, 0))
    assert old[0][0] == cs.FAIL                                  # Python too old
