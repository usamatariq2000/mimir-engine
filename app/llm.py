"""Provider-agnostic LLM access (LiteLLM).

The whole engine talks to models through these two functions. Which model —
local Ollama today, Claude/GPT later — is purely an env decision.
"""

import litellm

from .config import settings

litellm.suppress_debug_info = True


def _kwargs() -> dict:
    kw: dict = {"model": settings.llm_model}
    if settings.llm_model.startswith("ollama/"):
        kw["api_base"] = settings.ollama_base_url
        kw["keep_alive"] = "60m"  # keep the model resident between runs
    return kw


async def available() -> bool:
    """Cheap liveness probe so callers can fall back gracefully."""
    try:
        await litellm.acompletion(
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=4,
            timeout=90,  # cold model load can exceed 30s
            **_kwargs(),
        )
        return True
    except Exception:
        return False


async def complete(messages: list[dict], **extra) -> str:
    resp = await litellm.acompletion(messages=messages, **_kwargs(), **extra)
    return resp.choices[0].message.content or ""


async def complete_with_tools(messages: list[dict], tools: list[dict], **extra):
    """One tool-calling turn. Returns the raw message (content and/or
    tool_calls) so the runtime owns the loop."""
    resp = await litellm.acompletion(
        messages=messages,
        tools=tools,
        **_kwargs(),
        **extra,
    )
    return resp.choices[0].message
