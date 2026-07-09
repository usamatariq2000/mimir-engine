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
from . import broker, ingestion, knowledge, vault
from .db import AuditEvent, ChatSession, Memory, Run, System, Tool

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

SAFE_UNKNOWN = (
    "I don't have that documented in my knowledge base, so I won't guess. "
    "I can explain what Mimir is, how coupling systems / tools / runs / approvals work, "
    "the deck and its controls, the Monitor tab, or the engine's capabilities — "
    "or I can act on your systems if you tell me what you want done."
)


async def _stream_reply(messages: list[dict], emit, **extra) -> str:
    """Stream the model's answer as token events; return the full text.
    The deck appends each delta live, so the reply 'types' itself."""
    await emit({"type": "reply_start"})
    parts: list[str] = []
    async for delta in llm.stream(messages, **extra):
        parts.append(delta)
        await emit({"type": "token", "text": delta})
    full = _clean_summary("".join(parts))
    await emit({"type": "reply_end"})
    return full


def _spawn_distill(run_id: str, text: str, reply: str) -> None:
    import asyncio as _asyncio

    _asyncio.create_task(_distill_memories(run_id, f"OPERATOR: {text}\nMIMIR: {reply}"))


CONVERSE_PROMPT = """You are Mimir, an AI operator in an ongoing conversation with a human
operator, able to execute real actions in their business systems through tools.

Rules of engagement:
1. YOU KNOW NOTHING YOU HAVEN'T FETCHED. If a fact about current data does not
   come from a tool result VISIBLE IN THIS CONVERSATION, you do not know it —
   call the read tool. Never claim data "was already received" unless the tool
   result is literally in this conversation.
2. DISCUSS FIRST. For ambiguous, risky, or impactful requests: gather facts
   with read tools, then reply with a short plan or clarifying question
   (concrete numbers, plain text). Do NOT execute mutating actions yet.
3. CONFIRM BEFORE ACTING. Only call write/mutating tools after the operator
   clearly says yes to your plan — and only with ids taken from tool results
   in this conversation, never invented ones.
4. Read-only tools may be used freely at any time.
5. Reply in PLAIN TEXT, never JSON. Be brief and precise. Never invent
   results — only report what tools actually returned.
6. This conversation persists: use what was said and learned earlier.

Durable knowledge from previous sessions:
{memories}

Knowledge relevant to the operator's current message (retrieved):
{retrieved}"""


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
    await _audit(db, run_id, "call", {"tool": tool.name, "url": url, "args": args})

    # Inject credentials HERE — the single place secrets live at call time. For a
    # 'login' system the broker mints/refreshes a token from the stored service-account
    # creds; for static schemes the vault translates the credential directly.
    async def _inject() -> tuple[dict, tuple | None]:
        if system.auth_type == "login":
            token = await broker.token_for(system)
            return ({"Authorization": f"Bearer {token}"} if token else {}), None
        if system.auth_type and system.auth_type != "none" and system.auth_enc:
            return vault.injection_for(system.auth_type, vault.decrypt_credential(system.auth_enc))
        return {}, None

    async def _send(auth_headers: dict, basic: tuple | None) -> dict:
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=settings.tool_timeout_s) as client:
                if tool.method == "GET":
                    resp = await client.get(url, params=args, headers=auth_headers, auth=basic)
                else:
                    resp = await client.request(tool.method, url, json=args, headers=auth_headers, auth=basic)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            try:
                body = resp.json()
            except json.JSONDecodeError:
                body = {"raw": resp.text[:2000]}
            return {"status": resp.status_code, "ms": elapsed_ms, "body": body}
        except httpx.HTTPError as exc:
            return {"status": 0, "ms": int((time.monotonic() - started) * 1000), "error": str(exc)}

    result = await _send(*(await _inject()))
    # login systems get one transparent retry: a 401/403 usually means the cached
    # token expired — drop it, re-login, and try once more before giving up.
    if result.get("status") in (401, 403) and system.auth_type == "login":
        broker.invalidate(system.id)
        result = await _send(*(await _inject()))
    # Auth failures still get a clear, actionable signal instead of a bare 401/403.
    if result.get("status") in (401, 403):
        result["auth_error"] = True
        result["hint"] = (
            f"Authentication failed ({result['status']}) for system '{system.name}'. Its stored "
            "credential is missing, invalid, or expired — reconnect it (rotate the credential) and retry."
        )

    await _audit(db, run_id, "response", {"tool": tool.name, **{k: result[k] for k in ("status", "ms")}})
    return result


async def run_intent(db: AsyncSession, intent: str, emit=_noop, operator: str = "") -> Run:
    run = Run(intent=intent, operator=operator)
    db.add(run)
    await db.commit()
    await _audit(db, run.id, "intent", {"text": intent, "operator": operator})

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
    # same router + grounding harness the conversational path uses — so /intents
    # is not a hallucination backdoor around the knowledge/grounding layer.
    run = await _route_and_run(db, run, intent, messages, emit)
    if run.status == "filed":
        await emit({"type": "filed", "run_id": run.id, "summary": run.summary})
    return run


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
    # degradation guard: a "tool call" emitted as prose is not an answer
    if '"function"' in text and '"name"' in text and text.startswith("{"):
        return "Done — the executed actions are in the record above. (The model's closing summary was malformed.)"
    if text.startswith("{"):
        try:
            data = json.loads(text)
            for key in ("message", "summary", "answer", "response", "text", "note", "reply"):
                if isinstance(data.get(key), str):
                    return data[key].strip()
            strings = [v for v in data.values() if isinstance(v, str)]
            if len(strings) == 1:
                return strings[0].strip()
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
    stalled_turns = 0  # consecutive turns that executed nothing new

    for _ in range(settings.max_agent_steps):
        await emit({"type": "thinking"})
        # circuit breaker: a stalled model gets its tools taken away so it
        # must answer the operator instead of orbiting the same calls
        if stalled_turns >= 2:
            messages.append(
                {
                    "role": "system",
                    "content": "Stop calling tools. Answer the operator NOW in plain text, "
                    "using only the tool results already in this conversation.",
                }
            )
            run.summary = await _stream_reply(messages, emit, temperature=0.1, max_tokens=400)
            break
        msg = await llm.complete_with_tools(messages, openai_tools, temperature=0.1)

        if not getattr(msg, "tool_calls", None):
            # the model is answering, not acting — stream that answer as it lands
            run.summary = await _stream_reply(
                messages + [{"role": "system", "content": "Summarize what you did (or answer) "
                             "in clean Markdown — short paragraphs, **bold**, lists where useful."}],
                emit,
                temperature=0.1,
                max_tokens=500,
            )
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

        executed_new = False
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
                executed_new = True
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)[:4000]}
            )
        stalled_turns = 0 if executed_new else stalled_turns + 1
    else:
        run.summary = run.summary or "Step budget exhausted before completion."

    run.steps = steps
    run.messages = messages  # kept: sessions and audits read the transcript
    run.pending = []
    run.status = "filed"
    await db.commit()
    await _audit(db, run.id, "verdict", {"summary": run.summary, "steps": len(steps)})
    return run


async def _memory_block(db: AsyncSession) -> str:
    rows = (
        (await db.execute(select(Memory).order_by(Memory.created_at.desc()).limit(15)))
        .scalars()
        .all()
    )
    if not rows:
        return "(nothing recorded yet)"
    return "\n".join(f"- {m.content}" for m in reversed(rows))


async def _distill_memories(run_id: str, exchange: str) -> None:
    """After a filed turn, extract at most 2 durable facts worth keeping —
    business vocabulary, operator preferences, corrections. Runs detached."""
    from .db import SessionLocal

    prompt = (
        "From this operator↔AI exchange, extract at most 2 SHORT facts worth "
        "remembering permanently (business terms, operator preferences, corrections). "
        'Reply ONLY JSON of the form {"facts": ["fact one", "fact two"]}. Use an empty '
        'list if nothing is durable.\n\nEXCHANGE:\n' + exchange[-3000:]
    )
    try:
        result = await llm.complete_json(
            [{"role": "user", "content": prompt}],
            validate=lambda o: (isinstance(o, dict) and isinstance(o.get("facts"), list),
                                "must be a JSON object with a 'facts' array"),
            max_tokens=200,
            temperature=0,
        )
        facts = (result or {}).get("facts") if isinstance(result, dict) else None
        if not isinstance(facts, list):
            return  # unvalidated → store nothing rather than garbage
        async with SessionLocal() as db:
            for f in facts[:2]:
                if isinstance(f, str) and 8 < len(f) < 300:
                    db.add(Memory(content=f.strip(), source_run=run_id))
            await db.commit()
    except Exception:
        pass  # memory is best-effort; never break a run


async def converse(db: AsyncSession, session: ChatSession, text: str, emit=_noop, operator: str = "") -> Run:
    """One conversational turn. The model may reply (discussion) or act
    (tools); either way the session's context persists and grows."""
    retrieved = await knowledge.retrieve(db, text, k=4)
    system_msg = {
        "role": "system",
        "content": CONVERSE_PROMPT.format(
            memories=await _memory_block(db),
            retrieved="\n".join(f"- {r}" for r in retrieved) or "(nothing matched)",
        ),
    }
    if session.messages:
        messages = [system_msg] + list(session.messages)[1:]  # refresh memories in the system slot
    else:
        messages = [system_msg]
    messages.append({"role": "user", "content": text})

    run = Run(intent=text, session_id=session.id, operator=operator)
    db.add(run)
    await db.commit()
    await _audit(db, run.id, "intent", {"text": text, "session": session.id, "operator": operator})

    run = await _route_and_run(db, run, text, messages, emit)

    if run.status == "filed":
        session.messages = run.messages
        await db.commit()
        import asyncio as _asyncio

        _asyncio.create_task(
            _distill_memories(run.id, f"OPERATOR: {text}\nMIMIR: {run.summary}")
        )
        # terminal event LAST — the SSE stream tears down the moment it sees it
        await emit({"type": "filed", "run_id": run.id, "summary": run.summary})
    return run


async def _route_and_run(db: AsyncSession, run: Run, text: str, messages: list[dict], emit) -> Run:
    """Shared brain for BOTH /intents and /chat: semantic router + grounding
    harness. offtopic → deterministic refusal; meta → grounded knowledge answer
    (no tools); action → the tool loop. Sets run status/summary/messages and
    returns; the CALLER emits the terminal 'filed' event after its bookkeeping."""
    route = await knowledge.route(text)
    await _audit(db, run.id, "routed", {"route": route})

    async def _safe_refusal() -> Run:
        run.summary, run.status = SAFE_UNKNOWN, "filed"
        run.messages = messages + [{"role": "assistant", "content": SAFE_UNKNOWN}]
        await db.commit()
        await _audit(db, run.id, "verdict", {"summary": SAFE_UNKNOWN, "steps": 0, "grounded": False})
        return run

    if route == "offtopic":
        return await _safe_refusal()

    if route == "meta":
        chunks, grounded = await knowledge.grounded_context(db, text)
        if not grounded:
            return await _safe_refusal()
        await emit({"type": "thinking"})
        grounded_msg = messages + [
            {
                "role": "system",
                "content": "Answer ONLY from these documented facts about the system:\n"
                + "\n".join(f"- {c}" for c in chunks)
                + "\nFormat your answer in clean Markdown: short paragraphs, **bold** key terms, "
                "lists where useful. If the facts don't fully cover it, say what you know and that "
                "the rest is not documented. Never invent features, buttons, or behavior.",
            }
        ]
        reply = await _stream_reply(grounded_msg, emit, temperature=0.2, max_tokens=500)
        run.summary, run.status, run.messages = reply, "filed", messages + [
            {"role": "assistant", "content": reply}
        ]
        await db.commit()
        await _audit(db, run.id, "verdict", {"summary": reply, "steps": 0, "grounded": True})
        return run

    # action → inject business context (description + glossary) of coupled
    # systems so the model resolves domain jargon, then run the tool loop.
    ctx = await _business_context(db)
    if ctx:
        messages = messages[:-1] + [{"role": "system", "content": ctx}] + messages[-1:]
    return await _continue_loop(db, run, messages, emit)


async def _business_context(db: AsyncSession) -> str:
    systems = (await db.execute(select(System))).scalars().all()
    blocks = [ingestion.context_block(sysm.context).strip() for sysm in systems if sysm.context]
    blocks = [b for b in blocks if b]
    return ("Business grounding for the connected systems:\n" + "\n".join(blocks)) if blocks else ""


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
    run = await _continue_loop(db, run, messages, emit)
    if run.status == "filed":
        if run.session_id:
            session = await db.get(ChatSession, run.session_id)
            if session is not None:
                session.messages = run.messages
                await db.commit()
        await emit({"type": "filed", "run_id": run.id, "summary": run.summary})
    return run
