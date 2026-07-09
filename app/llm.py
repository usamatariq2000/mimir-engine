"""Provider-agnostic LLM access (LiteLLM).

The whole engine talks to models through these two functions. Which model —
local Ollama today, Claude/GPT later — is purely an env decision.
"""

import asyncio
import time

import litellm

from .config import settings

litellm.suppress_debug_info = True


def _kwargs() -> dict:
    kw: dict = {"model": settings.llm_model}
    if settings.llm_model.startswith("ollama/"):
        kw["api_base"] = settings.ollama_base_url
        kw["keep_alive"] = "60m"  # keep the model resident between runs
    return kw


# Cached liveness so /health is instant. The probe itself is a real model call that
# can take up to 90s on a cold load — we must never make a caller (esp. /health) wait
# on that, or the UI sits in "demo mode" for the whole cold-start window.
_avail_ok = True            # optimistic until the first probe resolves
_avail_ts = 0.0
_AVAIL_TTL = 30.0
_probing = False


def available_cached() -> bool:
    """Last-known liveness, returned instantly (no model call)."""
    return _avail_ok


async def available() -> bool:
    """Liveness probe with a 30s cache. Fresh → instant; stale → one real probe."""
    global _avail_ok, _avail_ts
    if _avail_ts and (time.monotonic() - _avail_ts) < _AVAIL_TTL:
        return _avail_ok
    try:
        await litellm.acompletion(
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=4,
            timeout=90,  # cold model load can exceed 30s
            **_kwargs(),
        )
        _avail_ok = True
    except Exception:
        _avail_ok = False
    _avail_ts = time.monotonic()
    return _avail_ok


async def refresh_availability() -> None:
    """Background, non-blocking refresh of the cached liveness (deduped)."""
    global _probing
    if _probing:
        return
    _probing = True
    try:
        await available()
    finally:
        _probing = False


async def complete(messages: list[dict], **extra) -> str:
    resp = await litellm.acompletion(messages=messages, **_kwargs(), **extra)
    return resp.choices[0].message.content or ""


async def stream(messages: list[dict], **extra):
    """Yield text deltas as the model produces them (token streaming).
    Used for conversational replies so the deck 'types' the answer live."""
    resp = await litellm.acompletion(messages=messages, stream=True, **_kwargs(), **extra)
    async for chunk in resp:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _extract_json(text: str):
    """Pull the first JSON value out of a model response (tolerates prose,
    ```json fences, leading/trailing junk). Returns the parsed value or None."""
    import json as _json
    import re as _re

    t = (text or "").strip()
    fence = _re.search(r"```(?:json)?\s*(.*?)```", t, _re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    try:
        return _json.loads(t)
    except _json.JSONDecodeError:
        pass
    match = _re.search(r"(\{.*\}|\[.*\])", t, _re.DOTALL)
    if match:
        try:
            return _json.loads(match.group(0))
        except _json.JSONDecodeError:
            return None
    return None


async def complete_json(
    messages: list[dict],
    validate=None,
    repair_attempts: int = 2,
    **extra,
):
    """Structured generation with validate-and-repair (Doctrine #4: structured
    over parsed). Constrains the model to JSON at the API level where supported
    (Ollama `format=json`), then validates the parsed value against `validate`
    (a `(obj) -> (ok, reason)` predicate). On failure, feeds the model its own
    output plus the error and re-asks — up to `repair_attempts` times. Returns
    the validated object, or None if it never conforms (caller then refuses or
    falls back deterministically — never trusts unvalidated output)."""
    kw = dict(extra)
    if settings.llm_model.startswith("ollama/"):
        # grammar-constrained JSON: the model literally cannot emit non-JSON
        kw.setdefault("response_format", {"type": "json_object"})
    convo = list(messages)
    for _ in range(repair_attempts + 1):
        raw = await complete(convo, **kw)
        obj = _extract_json(raw)
        if obj is None:
            err = "Your output was not valid JSON. Reply with ONLY a JSON value — no prose, no code fences."
        elif validate is not None:
            ok, reason = validate(obj)
            err = None if ok else f"Your JSON is invalid: {reason}. Reply with ONLY corrected JSON."
        else:
            err = None
        if err is None:
            return obj
        convo = list(messages) + [
            {"role": "assistant", "content": (raw or "")[:2000]},
            {"role": "user", "content": err},
        ]
    return None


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
