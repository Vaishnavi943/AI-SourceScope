"""One wrapper for every LLM provider. `stream_completion` yields:
    {"type": "token", "text": "..."}                      many times
    {"type": "usage", "input_tokens": n, "output_tokens": n}   once at the end (None if unknown)
Providers: claude, openai, groq (groq uses the OpenAI-compatible API). Add another by
adding one branch below."""
from typing import Iterator

from app.config import settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LLMConfigError(RuntimeError):
    pass


# provider -> (environment variable the user sets, attribute on settings)
PROVIDERS = {"claude": ("ANTHROPIC_API_KEY", "anthropic_api_key"), "openai": ("OPENAI_API_KEY", "openai_api_key"),
             "groq": ("GROQ_API_KEY", "groq_api_key")}


def llm_status() -> dict:
    """Is the answering model usable? Never includes the key itself."""
    provider = settings.llm_provider.lower()
    if provider not in PROVIDERS:
        return {"provider": provider, "model": settings.llm_model, "configured": False,
                "problem": f"LLM_PROVIDER '{provider}' is not supported (use claude, openai or groq)"}
    env_name, attr = PROVIDERS[provider]
    ok = bool(getattr(settings, attr, ""))
    return {"provider": provider, "model": settings.llm_model, "configured": ok, "problem": None if ok else f"{env_name} is not set"}


def llm_hint() -> str:
    """One plain-English sentence telling the user how to fix a missing / wrong LLM setup."""
    st = llm_status()
    return (f"The language model is not configured: {st['problem']}. Edit backend/.env, then restart the backend "
            f"(Ctrl+C, then: uvicorn app.main:app --reload). Search and the retrieved passages still work without it.")



def _claude(system: str, user: str, max_tokens: int | None = None) -> Iterator[dict]:
    if not settings.anthropic_api_key:
        raise LLMConfigError("ANTHROPIC_API_KEY is not set in backend/.env")

    import anthropic

    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key
    )

    with client.messages.stream(
        model=settings.llm_model,
        max_tokens=max_tokens or settings.llm_max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    ) as stream:

        for text in stream.text_stream:
            yield {"type": "token", "text": text}

        usage = stream.get_final_message().usage

    yield {
        "type": "usage",
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens
    }



def _openai_compatible(system: str, user: str, api_key: str, base_url: str | None, name: str,
                       max_tokens: int | None = None) -> Iterator[dict]:
    if not api_key:
        raise LLMConfigError(f"{name.upper()}_API_KEY is not set in backend/.env")
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    stream = client.chat.completions.create(
        model=settings.llm_model, max_tokens=max_tokens or settings.llm_max_tokens, temperature=0, stream=True,
        stream_options={"include_usage": True},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    usage = None
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield {"type": "token", "text": chunk.choices[0].delta.content}
        if getattr(chunk, "usage", None):
            usage = chunk.usage
    yield {"type": "usage", "input_tokens": getattr(usage, "prompt_tokens", None),
           "output_tokens": getattr(usage, "completion_tokens", None)}


def stream_completion(system: str, user: str, max_tokens: int | None = None) -> Iterator[dict]:
    provider = settings.llm_provider.lower()
    if provider == "claude":
        yield from _claude(system, user, max_tokens)
    elif provider == "openai":
        yield from _openai_compatible(system, user, settings.openai_api_key, None, "openai", max_tokens)
    elif provider == "groq":
        yield from _openai_compatible(system, user, settings.groq_api_key, GROQ_BASE_URL, "groq", max_tokens)
    else:
        raise LLMConfigError(f"LLM_PROVIDER '{provider}' is not supported (use claude, openai or groq)")
