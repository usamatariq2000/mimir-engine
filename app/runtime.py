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

Emit = "callable[[dict], typing.Awaitable[None]] | None"


async def _noop(_: dict) -> None:
    return None


SYSTEM_PROMPT = """You are Mimir, an execution layer operating real business systems.
You are given tools generated from the connected systems' APIs. To fulfil the
operator's intent: select and call tools, read their results, and continue
until done. Never repeat a tool call you already made with identical
arguments — reuse its result. When finished, reply in PLAIN TEXT (no JSON):
a short summary of what you did with concrete numbers. Never invent results —
only report what tool calls returned."""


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


async def run_intent(db: AsyncSession, intent: str, emit=_noop) -> Run:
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
    return await _continue_loop(db, run, messages, emit)


def _serialize_calls(tool_calls) -> list[dict]:
    return [
        {
            "id": c.id,
            "type": "function",
            "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"},
        }
        for c in tool_calls
    ]


async def _run_call(
    db: AsyncSession, run: Run, call: dict, by_name: dict, systems: dict, steps: list[dict], emit=_noop
) -> dict:
    """Execute one (serialized) tool call and record the step."""
    tool = by_name.get(call["function"]["name"])
    if tool is None:
        return {"error": f"unknown tool {call['function']['name']}"}
    await _audit(db, run.id, "tool_selected", {"tool": tool.name})
    await emit({"type": "executing", "tool": tool.name, "system": systems[tool.system_id].name})
    try:
        args = json.loads(call["function"]["arguments"])
    except json.JSONDecodeError:
        args = {}
    result = await _execute(db, run.id, tool, systems[tool.system_id], args)
    step = {
        "tool": tool.name,
        "system": systems[tool.system_id].name,
        "status": result.get("status"),
        "ms": result.get("ms"),
    }
    steps.append(step)
    await emit({"type": "step", "step": step})
    return result


def _clean_summary(raw: str) -> str:
    """Small models sometimes wrap their final answer in JSON — unwrap it."""
    text = raw.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            for key in ("message", "summary", "answer", "response", "text"):
                if isinstance(data.get(key), str):
                    return data[key].strip()
        except json.JSONDecodeError:
            pass
    return text


async def _continue_loop(db: AsyncSession, run: Run, messages: list[dict], emit=_noop) -> Run:
    """The agent loop. Pauses (status=held) the first time the model asks for
    an approval-gated tool; /runs/{id}/approve resumes it from here."""
    tools = (await db.execute(select(Tool))).scalars().all()
    systems = {s.id: s for s in (await db.execute(select(System))).scalars().all()}
    by_name = {t.name: t for t in tools}
    openai_tools = [_to_openai_tool(t) for t in tools]
    steps: list[dict] = list(run.steps or [])
    seen: dict[tuple, dict] = {}  # (tool, args) → result: small models love to repeat calls

    for _ in range(settings.max_agent_steps):
        await emit({"type": "thinking"})
        msg = await llm.complete_with_tools(messages, openai_tools, temperature=0.1)

        if not getattr(msg, "tool_calls", None):
            run.summary = _clean_summary(msg.content or "")
            break

        calls = _serialize_calls(msg.tool_calls)
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": calls})

        needs_approval = [
            c
            for c in calls
            if by_name.get(c["function"]["name"])
            and by_name[c["function"]["name"]].permission == "approval"
        ]

        # ── The gate. Sensitive actions wait for a human. ──
        if needs_approval and not run.approval_granted and not run.denied:
            run.status = "held"
            run.messages = messages
            run.pending = [
                {
                    "id": c["id"],
                    "tool": c["function"]["name"],
                    "args": c["function"]["arguments"],
                    "system": systems[by_name[c["function"]["name"]].system_id].name,
                }
                for c in needs_approval
            ]
            run.steps = steps
            await db.commit()
            await _audit(db, run.id, "held", {"pending": [p["tool"] for p in run.pending]})
            await emit({"type": "held", "run_id": run.id, "pending": run.pending})
            return run

        for call in calls:
            gated = (
                by_name.get(call["function"]["name"])
                and by_name[call["function"]["name"]].permission == "approval"
            )
            key = (call["function"]["name"], call["function"]["arguments"])
            if gated and run.denied:
                result = {"denied": True, "note": "Operator denied this action. Do not retry it."}
            elif key in seen:
                result = {
                    "note": "REPEAT CALL — you already ran this exact call; result repeated below. Do not call it again.",
                    "previous_result": seen[key],
                }
            else:
                result = await _run_call(db, run, call, by_name, systems, steps, emit)
                seen[key] = result
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)[:4000]}
            )
    else:
        run.summary = run.summary or "Step budget exhausted before completion."

    run.steps = steps
    run.messages = []  # conversation no longer needed once filed
    run.pending = []
    run.status = "filed"
    await db.commit()
    await _audit(db, run.id, "verdict", {"summary": run.summary, "steps": len(steps)})
    await emit({"type": "filed", "run_id": run.id, "summary": run.summary})
    return run


async def resolve_approval(db: AsyncSession, run: Run, approved: bool, operator: str = "operator", emit=_noop) -> Run:
    """Human verdict on a held run. The approval itself is audited, then the
    loop resumes with the gate opened (or the actions marked denied)."""
    if run.status != "held":
        return run

    await _audit(
        db,
        run.id,
        "approval" if approved else "denial",
        {"by": operator, "pending": [p["tool"] for p in (run.pending or [])]},
    )
    messages = list(run.messages or [])
    run.approval_granted = approved
    run.denied = not approved
    run.status = "running"
    run.pending = []
    await db.commit()

    # Re-play the held assistant turn's calls now that the gate has a verdict:
    # the last message is the assistant turn whose calls were never answered.
    steps: list[dict] = list(run.steps or [])
    tools = (await db.execute(select(Tool))).scalars().all()
    systems = {s.id: s for s in (await db.execute(select(System))).scalars().all()}
    by_name = {t.name: t for t in tools}
    last = messages[-1]
    for call in last.get("tool_calls", []):
        gated = (
            by_name.get(call["function"]["name"])
            and by_name[call["function"]["name"]].permission == "approval"
        )
        if gated and not approved:
            result = {"denied": True, "note": "Operator denied this action. Do not retry it."}
        else:
            result = await _run_call(db, run, call, by_name, systems, steps, emit)
        messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)[:4000]}
        )
    run.steps = steps
    await db.commit()
    return await _continue_loop(db, run, messages, emit)
