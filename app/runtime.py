"""Agent runtime (7.5) + execution engine (7.6) + audit (7.8).

The loop: intent → model selects tools → executor performs real HTTP calls
against the coupled system → results feed back → repeat until the model
answers in prose or the step budget runs out. Every hop lands in the audit
table before anything else happens — the record is the product.
"""

import json
import time

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import llm
from .config import settings
from .db import AuditEvent, Run, System, Tool

SYSTEM_PROMPT = """You are Mimir, an execution layer operating real business systems.
You are given tools generated from the connected systems' APIs. To fulfil the
operator's intent: select and call tools, read their results, and continue
until done. Then reply with a short plain-language summary of what you did,
with concrete numbers. Never invent results — only report what tool calls
returned."""


async def _audit(db: AsyncSession, run_id: str | None, kind: str, payload: dict) -> None:
    db.add(AuditEvent(run_id=run_id, kind=kind, payload=payload))
    await db.commit()


def _to_openai_tool(t: Tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": (t.purpose or t.description)[:500],
            "parameters": t.parameters or {"type": "object", "properties": {}},
        },
    }


async def _execute(db: AsyncSession, run_id: str, tool: Tool, system: System, args: dict) -> dict:
    """The executor: real HTTP with normalization + timing. Credentials would
    be injected here from the vault — the model never sees this function."""
    path = tool.path
    for key, val in list(args.items()):
        if "{" + key + "}" in path:
            path = path.replace("{" + key + "}", str(val))
            args.pop(key)

    url = system.base_url.rstrip("/") + path
    started = time.monotonic()
    await _audit(db, run_id, "call", {"tool": tool.name, "url": url, "args": args})

    try:
        async with httpx.AsyncClient(timeout=settings.tool_timeout_s) as client:
            if tool.method == "GET":
                resp = await client.get(url, params=args)
            else:
                resp = await client.request(tool.method, url, json=args)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        try:
            body = resp.json()
        except json.JSONDecodeError:
            body = {"raw": resp.text[:2000]}
        result = {"status": resp.status_code, "ms": elapsed_ms, "body": body}
    except httpx.HTTPError as exc:
        result = {"status": 0, "ms": int((time.monotonic() - started) * 1000), "error": str(exc)}

    await _audit(db, run_id, "response", {"tool": tool.name, **{k: result[k] for k in ("status", "ms")}})
    return result


async def run_intent(db: AsyncSession, intent: str) -> Run:
    run = Run(intent=intent)
    db.add(run)
    await db.commit()
    await _audit(db, run.id, "intent", {"text": intent})

    tools = (await db.execute(select(Tool))).scalars().all()
    systems = {s.id: s for s in (await db.execute(select(System))).scalars().all()}
    by_name = {t.name: t for t in tools}

    if not tools:
        run.status, run.summary = "failed", "No systems coupled — ingest a spec first."
        await db.commit()
        return run
    if not await llm.available():
        run.status = "failed"
        run.summary = (
            f"No LLM reachable at {settings.llm_model}. "
            "Install Ollama and `ollama pull qwen2.5:7b`, or set LLM_MODEL/API key envs."
        )
        await db.commit()
        return run

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": intent},
    ]
    openai_tools = [_to_openai_tool(t) for t in tools]
    steps: list[dict] = []

    for _ in range(settings.max_agent_steps):
        msg = await llm.complete_with_tools(messages, openai_tools, temperature=0.1)

        if not getattr(msg, "tool_calls", None):
            run.summary = (msg.content or "").strip()
            break

        messages.append(
            {"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls}
        )
        for call in msg.tool_calls:
            tool = by_name.get(call.function.name)
            if tool is None:
                result = {"error": f"unknown tool {call.function.name}"}
            else:
                await _audit(db, run.id, "tool_selected", {"tool": tool.name})
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = await _execute(db, run.id, tool, systems[tool.system_id], args)
                steps.append(
                    {
                        "tool": tool.name,
                        "system": systems[tool.system_id].name,
                        "status": result.get("status"),
                        "ms": result.get("ms"),
                    }
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result)[:4000],
                }
            )
    else:
        run.summary = run.summary or "Step budget exhausted before completion."

    run.steps = steps
    run.status = "filed"
    await db.commit()
    await _audit(db, run.id, "verdict", {"summary": run.summary, "steps": len(steps)})
    return run
