"""Mimir Engine — the AI execution layer, as an API.

POST /systems           couple a system (spec URL) → tools + capability evaluation
GET  /systems           list coupled systems
GET  /systems/{id}      one system with its tools + capabilities
POST /intents           run an intent through the agent → filed run record
GET  /runs / /runs/{id} execution records
GET  /audit             the append-only causal chain
GET  /health            engine + LLM liveness (the deck's boot preflight)
"""

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import delete as sa_delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import auth, knowledge, llm, vault
from .db import AuditEvent, ChatSession, Memory, Run, SessionLocal, System, Tool, User, init_db
from . import ingestion
from .ingestion import evaluate_capabilities, infer_from_doc, ingest_spec
from .runtime import converse, resolve_approval, run_intent


def _run_payload(run: Run) -> dict:
    return {
        "id": run.id,
        "status": run.status,
        "summary": run.summary,
        "steps": run.steps,
        "pending": run.pending or [],
    }


async def _keep_model_warm() -> None:
    """Ollama unloads idle models; a cold reload costs ~20-60s and made the
    deck think there was no model. Nudge it awake every 10 minutes."""
    import httpx

    from .config import settings

    if not settings.llm_model.startswith("ollama/"):
        return
    model = settings.llm_model.split("/", 1)[1]
    while True:
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                await client.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json={"model": model, "prompt": "ok", "stream": False, "keep_alive": "60m"},
                )
        except Exception:
            pass  # ollama down — probe stays honest, deck shows "no model"
        await asyncio.sleep(600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    warmer = asyncio.create_task(_keep_model_warm())
    yield
    warmer.cancel()


app = FastAPI(title="Mimir Engine", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3002"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def get_db():
    async with SessionLocal() as session:
        yield session


class AuthConfig(BaseModel):
    type: str = "none"  # none | bearer | api_key | basic | login
    token: str | None = None
    header: str | None = None
    value: str | None = None
    username: str | None = None
    password: str | None = None
    # login scheme: service-account creds (username/password above) + a recipe that
    # says how to exchange them for a token (see app/broker.py for the shape).
    recipe: dict | None = None


class BusinessContext(BaseModel):
    description: str | None = None
    glossary: dict[str, str] | None = None


class CoupleSystem(BaseModel):
    name: str
    base_url: str
    spec_url: str | None = None  # documented API: OpenAPI spec URL
    doc: str | None = None       # undocumented API: pasted human-written docs
    auth: AuthConfig | None = None
    context: BusinessContext | None = None


class DraftSystem(BaseModel):
    """Commissioning step 1 input — same sources as CoupleSystem, but base_url
    is optional here because eliciting it is often the point of the interview."""
    name: str
    base_url: str | None = None
    spec_url: str | None = None
    doc: str | None = None
    context: BusinessContext | None = None


class ClarifyDraft(BaseModel):
    interpretation: dict            # the current draft, round-tripped by the client
    message: str                    # operator's natural-language reply
    history: list[dict] = []        # prior {role, content} turns


class CommitSystem(BaseModel):
    name: str
    interpretation: dict            # the operator-confirmed draft
    auth: AuthConfig | None = None


class RotateAuth(BaseModel):
    auth: AuthConfig | None = None  # new credential; None/omitted clears it to 'none'


class DiscoverLogin(BaseModel):
    base_url: str
    username: str
    password: str
    doc: str | None = None          # docs to find the login endpoint in (if login_path absent)
    login_path: str | None = None   # skip discovery of the endpoint if the operator knows it


class Register(BaseModel):
    name: str
    email: str
    password: str


class Login(BaseModel):
    email: str
    password: str


class Intent(BaseModel):
    text: str


class ChatTurn(BaseModel):
    text: str
    session_id: str | None = None


@app.get("/health")
async def health():
    # MUST stay instant — the deck polls this to decide "engine live" vs "demo mode".
    # Never await the model probe here (cold load can take up to 90s and would strand
    # the UI in demo mode); return the cached liveness and refresh it in the background.
    import asyncio

    from .config import settings as _s
    asyncio.create_task(llm.refresh_availability())
    return {"engine": "ok", "llm": llm.available_cached(), "model": _s.llm_model}


def _auth_payload(user: User) -> dict:
    return {"token": auth.issue_token(user), "user": {"id": user.id, "email": user.email, "name": user.name}}


@app.post("/auth/register", status_code=201)
async def register(body: Register, db: AsyncSession = Depends(get_db)):
    email = body.email.strip().lower()
    if "@" not in email or len(body.password) < 6:
        raise HTTPException(422, "valid email and a 6+ character password are required")
    exists = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if exists:
        raise HTTPException(409, "an account with that email already exists")
    user = User(email=email, name=body.name.strip(), password_hash=auth.hash_password(body.password))
    db.add(user)
    db.add(AuditEvent(kind="account_created", payload={"email": email}))
    await db.commit()
    return _auth_payload(user)


@app.post("/auth/login")
async def login(body: Login, db: AsyncSession = Depends(get_db)):
    email = body.email.strip().lower()
    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is None or not auth.verify_password(body.password, user.password_hash):
        raise HTTPException(401, "wrong email or password")
    return _auth_payload(user)


@app.get("/auth/me")
async def me(user: User = Depends(auth.current_user)):
    return {"id": user.id, "email": user.email, "name": user.name}


def _encode_auth(cfg: "AuthConfig | None") -> tuple[str, str]:
    """(auth_type, encrypted blob) from an auth config — '' blob if none."""
    if cfg and cfg.type == "login" and cfg.recipe:
        # store the service-account creds + login recipe together, encrypted
        blob = {"username": cfg.username, "password": cfg.password, "recipe": cfg.recipe}
        return "login", vault.encrypt_credential(blob)
    if cfg and cfg.type in vault.SCHEMES and cfg.type != "none":
        cred = {k: v for k, v in cfg.model_dump().items() if k not in ("type", "recipe") and v is not None}
        return cfg.type, vault.encrypt_credential(cred)
    return "none", ""


async def _persist_system(
    db: AsyncSession, *, name: str, base_url: str, spec_url: str,
    tool_defs: list[dict], capabilities: dict, ctx: dict, auth_cfg,
) -> dict:
    """Create the System + Tool rows, audit, and index knowledge. Shared by the
    one-shot couple path and the commissioning commit — one place builds systems."""
    auth_type, auth_enc = _encode_auth(auth_cfg)
    system = System(
        name=name, base_url=base_url, spec_url=spec_url or "",
        capabilities=capabilities, auth_type=auth_type, auth_enc=auth_enc, context=ctx,
    )
    db.add(system)
    await db.flush()
    for t in tool_defs:
        db.add(Tool(system_id=system.id, purpose=capabilities.get("tools", {}).get(t["name"], ""), **t))
    db.add(AuditEvent(kind="system_coupled", payload={"system": name, "tools": len(tool_defs)}))
    await db.commit()
    tools_rows = (await db.execute(select(Tool).where(Tool.system_id == system.id))).scalars().all()
    await knowledge.index_system(db, system, tools_rows)
    return {"id": system.id, "name": system.name, "tool_count": len(tool_defs), "capabilities": capabilities}


async def _draft_from_source(body: "CoupleSystem | DraftSystem") -> tuple[dict, list[dict]]:
    """spec_url OR doc → (spec, tool_defs). Raises 422 with a clear reason."""
    if body.spec_url:
        try:
            return await ingest_spec(body.spec_url)
        except Exception as exc:
            raise HTTPException(422, f"Could not ingest spec: {exc}") from exc
    if body.doc:
        spec, tool_defs = await infer_from_doc(body.doc)
        if not tool_defs:
            raise HTTPException(
                422,
                "Could not infer any operations from the document. Provide clearer docs "
                "listing endpoints/methods, or connect an OpenAPI spec URL.",
            )
        return spec, tool_defs
    raise HTTPException(422, "Provide either spec_url (documented) or doc (undocumented).")


@app.post("/systems", status_code=201)
async def couple_system(body: CoupleSystem, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    """One-shot couple (used by the documented/OpenAPI path)."""
    spec, tool_defs = await _draft_from_source(body)
    ctx = body.context.model_dump(exclude_none=True) if body.context else {}
    capabilities = await evaluate_capabilities(spec, tool_defs, ctx)
    return await _persist_system(
        db, name=body.name, base_url=body.base_url, spec_url=body.spec_url or "",
        tool_defs=tool_defs, capabilities=capabilities, ctx=ctx, auth_cfg=body.auth,
    )


# Drafting a big undocumented API can take minutes on a local model (the AI reads
# and normalizes every endpoint). A single blocking request would time out somewhere
# in the browser→proxy→engine chain, so the draft runs as a background JOB the client
# POLLS — each poll is instant, nothing holds a connection open for minutes.
_DRAFT_JOBS: dict[str, dict] = {}


async def _run_draft(job_id: str, body: "DraftSystem") -> None:
    try:
        spec, tool_defs = await _draft_from_source(body)
        ctx = body.context.model_dump(exclude_none=True) if body.context else {}
        capabilities = await evaluate_capabilities(spec, tool_defs, ctx)
        gaps = ingestion.compute_gaps(body.base_url, tool_defs, capabilities, spec)
        _DRAFT_JOBS[job_id] = {
            "status": "done",
            "result": {
                "name": body.name,
                "title": spec.get("info", {}).get("title", body.name),
                "base_url": body.base_url or "",
                "tools": tool_defs,
                "capabilities": capabilities,
                "context": ctx,
                "gaps": gaps,
            },
        }
    except HTTPException as exc:
        _DRAFT_JOBS[job_id] = {"status": "error", "detail": exc.detail}
    except Exception as exc:  # noqa: BLE001 — a draft crash must not take the server down
        _DRAFT_JOBS[job_id] = {"status": "error", "detail": f"drafting failed: {exc}"}


@app.post("/systems/draft", status_code=202)
async def draft_system(body: DraftSystem, user: User = Depends(auth.current_user)):
    """Commissioning step 1 — kick off inference as a background job, return its id.
    NOTHING is persisted; the client polls /systems/draft/{job_id} for the result."""
    import secrets

    job_id = secrets.token_hex(8)
    _DRAFT_JOBS[job_id] = {"status": "pending"}
    asyncio.create_task(_run_draft(job_id, body))
    return {"job_id": job_id, "status": "pending"}


@app.get("/systems/draft/{job_id}")
async def draft_status(job_id: str, user: User = Depends(auth.current_user)):
    """Poll a draft job: {status: pending} | {status: done, result} | {status: error, detail}."""
    job = _DRAFT_JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown or expired draft job")
    if job.get("status") in ("done", "error"):
        _DRAFT_JOBS.pop(job_id, None)  # one-shot: free it once collected
    return job


@app.post("/systems/clarify")
async def clarify_draft(body: ClarifyDraft, user: User = Depends(auth.current_user)):
    """Commissioning step 2 — one confirmation turn. The model proposes a reply +
    structured patch; code applies it and recomputes the open questions."""
    return await ingestion.clarify(body.interpretation, body.message, body.history)


@app.post("/systems/commit", status_code=201)
async def commit_system(body: CommitSystem, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    """Commissioning step 3 — the gate. Persist the operator-confirmed interpretation."""
    interp = body.interpretation
    base_url = (interp.get("base_url") or "").strip()
    tool_defs = interp.get("tools") or []
    if not base_url:
        raise HTTPException(422, "A base URL is required to execute against — confirm it before committing.")
    if not tool_defs:
        raise HTTPException(422, "No operations to commit.")
    return await _persist_system(
        db, name=body.name, base_url=base_url, spec_url="",
        tool_defs=tool_defs, capabilities=interp.get("capabilities", {}),
        ctx=interp.get("context") or {}, auth_cfg=body.auth,
    )


@app.get("/systems")
async def list_systems(db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    import httpx

    systems = (await db.execute(select(System))).scalars().all()
    counts = {
        s.id: len((await db.execute(select(Tool).where(Tool.system_id == s.id))).scalars().all())
        for s in systems
    }

    async def ping(sys: System) -> dict:
        """Real liveness: hit the spec URL, measure the wire."""
        import time as _t

        started = _t.monotonic()
        try:
            # doc-ingested systems have no spec URL — ping the API root instead
            probe_url = sys.spec_url or sys.base_url
            async with httpx.AsyncClient(timeout=3) as client:
                resp = await client.get(probe_url)
            ok = resp.status_code < 500
            latency = int((_t.monotonic() - started) * 1000)
        except httpx.HTTPError:
            ok, latency = False, None
        return {
            "id": sys.id,
            "name": sys.name,
            "status": "online" if ok else "offline",
            "latency_ms": latency,
            "tool_count": counts[sys.id],
        }

    return list(await asyncio.gather(*(ping(s) for s in systems)))


@app.post("/systems/discover-login")
async def discover_login(body: DiscoverLogin, user: User = Depends(auth.current_user)):
    """Probe a login flow: AI proposes the login endpoint + token field, a REAL test
    login proves it, and a deterministic recipe is returned for the operator to confirm.
    Nothing is persisted; the token itself is never returned (only a masked preview)."""
    return await ingestion.discover_login(
        body.base_url, body.doc or "", body.username, body.password, body.login_path
    )


@app.patch("/systems/{system_id}/auth")
async def rotate_auth(system_id: str, body: "RotateAuth", db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    """Rotate a system's credential in place — recover from an expired/invalid token
    WITHOUT deleting and re-coupling (which would discard its context + knowledge).
    Re-encrypts and swaps the vault blob; the secret is never returned."""
    system = await db.get(System, system_id)
    if system is None:
        raise HTTPException(404, "unknown system")
    system.auth_type, system.auth_enc = _encode_auth(body.auth)
    db.add(AuditEvent(kind="credential_rotated", payload={"system": system.name, "auth_type": system.auth_type}))
    await db.commit()
    return {"id": system.id, "name": system.name, "auth_type": system.auth_type}


@app.delete("/systems/{system_id}", status_code=204)
async def delete_system(system_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    system = await db.get(System, system_id)
    if system is None:
        raise HTTPException(404, "unknown system")
    await db.execute(sa_delete(Tool).where(Tool.system_id == system_id))
    await db.flush()
    await db.delete(system)
    db.add(AuditEvent(kind="system_decoupled", payload={"system": system.name}))
    await db.commit()


@app.get("/systems/{system_id}")
async def get_system(system_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    system = await db.get(System, system_id)
    if system is None:
        raise HTTPException(404, "unknown system")
    tools = (await db.execute(select(Tool).where(Tool.system_id == system_id))).scalars().all()
    return {
        "id": system.id,
        "name": system.name,
        "base_url": system.base_url,
        "auth_type": system.auth_type,
        "context": system.context,
        "capabilities": system.capabilities,
        "tools": [
            {
                "name": t.name,
                "method": t.method,
                "path": t.path,
                "permission": t.permission,
                "purpose": t.purpose or t.description,
            }
            for t in tools
        ],
    }


@app.post("/intents", status_code=201)
async def post_intent(body: Intent, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    run = await run_intent(db, body.text, operator=user.email)
    return _run_payload(run)


TERMINAL_EVENTS = {"held", "filed", "failed"}


def _sse_stream(work) -> StreamingResponse:
    """Run `work(emit)` in a task with its own DB session; relay its events
    as Server-Sent Events until a terminal event lands."""
    queue: asyncio.Queue[dict] = asyncio.Queue()

    async def emit(event: dict) -> None:
        await queue.put(event)

    async def runner() -> None:
        try:
            async with SessionLocal() as session:
                run = await work(session, emit)
                if run is not None and run.status == "failed":
                    await queue.put({"type": "failed", "run_id": run.id, "summary": run.summary})
        except Exception as exc:  # surface crashes to the client, don't hang it
            await queue.put({"type": "failed", "summary": f"engine error: {exc}"})

    async def gen():
        task = asyncio.create_task(runner())
        try:
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event["type"] in TERMINAL_EVENTS:
                    break
        finally:
            task.cancel()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat/stream")
async def chat_stream(body: ChatTurn, user: User = Depends(auth.current_user)):
    """One conversational turn (SSE). Creates the session on first use and
    announces its id so the client can continue the same brain."""

    async def work(session_db: AsyncSession, emit):
        chat = None
        if body.session_id:
            chat = await session_db.get(ChatSession, body.session_id)
        if chat is None:
            chat = ChatSession()
            session_db.add(chat)
            await session_db.commit()
        await emit({"type": "session", "id": chat.id})
        return await converse(session_db, chat, body.text, emit, operator=user.email)

    return _sse_stream(work)


@app.get("/chat/{session_id}")
async def get_chat(session_id: str, db: AsyncSession = Depends(get_db)):
    chat = await db.get(ChatSession, session_id)
    if chat is None:
        raise HTTPException(404, "unknown session")
    visible = [
        {"role": m["role"], "text": m.get("content", "")}
        for m in (chat.messages or [])
        if m["role"] in ("user", "assistant") and m.get("content")
    ]
    return {"id": chat.id, "messages": visible}


@app.post("/knowledge/reindex")
async def reindex_knowledge(db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    """Rebuild the whole knowledge base: Mimir's self-docs + every coupled system."""
    total = await knowledge.index_self(db)
    for system in (await db.execute(select(System))).scalars().all():
        tools_rows = (
            await db.execute(select(Tool).where(Tool.system_id == system.id))
        ).scalars().all()
        total += await knowledge.index_system(db, system, tools_rows)
    return {"chunks": total, "embeddings": await knowledge.embeddings_available()}


@app.get("/memories")
async def list_memories(db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    rows = (await db.execute(select(Memory).order_by(Memory.created_at.desc()).limit(50))).scalars().all()
    return [{"content": m.content, "at": m.created_at.isoformat()} for m in rows]


@app.post("/intents/stream")
async def post_intent_stream(body: Intent, user: User = Depends(auth.current_user)):
    return _sse_stream(lambda session, emit: run_intent(session, body.text, emit, operator=user.email))


@app.post("/runs/{run_id}/resolve/stream")
async def resolve_stream(run_id: str, approved: bool = True, user: User = Depends(auth.current_user)):
    async def work(session: AsyncSession, emit):
        run = await session.get(Run, run_id)
        if run is None or run.status != "held":
            await emit({"type": "failed", "summary": "run not found or not held"})
            return None
        return await resolve_approval(session, run, approved=approved, operator=user.email, emit=emit)

    return _sse_stream(work)


@app.post("/runs/{run_id}/approve")
async def approve_run(run_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    run = await db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "unknown run")
    if run.status != "held":
        raise HTTPException(409, f"run is {run.status}, not held")
    run = await resolve_approval(db, run, approved=True, operator=user.email)
    return _run_payload(run)


@app.post("/runs/{run_id}/deny")
async def deny_run(run_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    run = await db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "unknown run")
    if run.status != "held":
        raise HTTPException(409, f"run is {run.status}, not held")
    run = await resolve_approval(db, run, approved=False, operator=user.email)
    return _run_payload(run)


@app.get("/runs")
async def list_runs(db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    runs = (await db.execute(select(Run).order_by(Run.created_at.desc()).limit(60))).scalars().all()
    return [
        {
            "id": r.id,
            "intent": r.intent,
            "status": r.status,
            "summary": r.summary,
            "steps": r.steps,
            "operator": r.operator or "",
            "created_at": r.created_at.isoformat(),
        }
        for r in runs
    ]


@app.get("/runs/{run_id}")
async def get_run(run_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    run = await db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "unknown run")
    events = (
        (await db.execute(select(AuditEvent).where(AuditEvent.run_id == run_id).order_by(AuditEvent.at)))
        .scalars()
        .all()
    )
    return {
        "id": run.id,
        "intent": run.intent,
        "status": run.status,
        "summary": run.summary,
        "steps": run.steps,
        "audit": [{"kind": e.kind, "payload": e.payload, "at": e.at.isoformat()} for e in events],
    }


@app.get("/audit")
async def list_audit(db: AsyncSession = Depends(get_db), user: User = Depends(auth.current_user)):
    events = (
        (await db.execute(select(AuditEvent).order_by(AuditEvent.at.desc()).limit(200))).scalars().all()
    )
    return [
        {"run_id": e.run_id, "kind": e.kind, "payload": e.payload, "at": e.at.isoformat()}
        for e in events
    ]
