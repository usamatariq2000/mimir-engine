"""Mimir Engine — the AI execution layer, as an API.

POST /systems           couple a system (spec URL) → tools + capability evaluation
GET  /systems           list coupled systems
GET  /systems/{id}      one system with its tools + capabilities
POST /intents           run an intent through the agent → filed run record
GET  /runs / /runs/{id} execution records
GET  /audit             the append-only causal chain
GET  /health            engine + LLM liveness (the deck's boot preflight)
"""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import llm
from .db import AuditEvent, Run, SessionLocal, System, Tool, init_db
from .ingestion import evaluate_capabilities, ingest_spec
from .runtime import resolve_approval, run_intent


def _run_payload(run: Run) -> dict:
    return {
        "id": run.id,
        "status": run.status,
        "summary": run.summary,
        "steps": run.steps,
        "pending": run.pending or [],
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    yield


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


class CoupleSystem(BaseModel):
    name: str
    spec_url: str
    base_url: str


class Intent(BaseModel):
    text: str


@app.get("/health")
async def health():
    return {"engine": "ok", "llm": await llm.available()}


@app.post("/systems", status_code=201)
async def couple_system(body: CoupleSystem, db: AsyncSession = Depends(get_db)):
    try:
        spec, tool_defs = await ingest_spec(body.spec_url)
    except Exception as exc:
        raise HTTPException(422, f"Could not ingest spec: {exc}") from exc

    capabilities = await evaluate_capabilities(spec, tool_defs)

    system = System(
        name=body.name, base_url=body.base_url, spec_url=body.spec_url, capabilities=capabilities
    )
    db.add(system)
    await db.flush()
    for t in tool_defs:
        db.add(
            Tool(
                system_id=system.id,
                purpose=capabilities.get("tools", {}).get(t["name"], ""),
                **t,
            )
        )
    db.add(AuditEvent(kind="system_coupled", payload={"system": body.name, "tools": len(tool_defs)}))
    await db.commit()
    return {
        "id": system.id,
        "name": system.name,
        "tool_count": len(tool_defs),
        "capabilities": capabilities,
    }


@app.get("/systems")
async def list_systems(db: AsyncSession = Depends(get_db)):
    systems = (await db.execute(select(System))).scalars().all()
    counts = {
        s.id: len((await db.execute(select(Tool).where(Tool.system_id == s.id))).scalars().all())
        for s in systems
    }
    return [
        {"id": s.id, "name": s.name, "status": s.status, "tool_count": counts[s.id]}
        for s in systems
    ]


@app.get("/systems/{system_id}")
async def get_system(system_id: str, db: AsyncSession = Depends(get_db)):
    system = await db.get(System, system_id)
    if system is None:
        raise HTTPException(404, "unknown system")
    tools = (await db.execute(select(Tool).where(Tool.system_id == system_id))).scalars().all()
    return {
        "id": system.id,
        "name": system.name,
        "base_url": system.base_url,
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
async def post_intent(body: Intent, db: AsyncSession = Depends(get_db)):
    run = await run_intent(db, body.text)
    return _run_payload(run)


@app.post("/runs/{run_id}/approve")
async def approve_run(run_id: str, db: AsyncSession = Depends(get_db)):
    run = await db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "unknown run")
    if run.status != "held":
        raise HTTPException(409, f"run is {run.status}, not held")
    run = await resolve_approval(db, run, approved=True)
    return _run_payload(run)


@app.post("/runs/{run_id}/deny")
async def deny_run(run_id: str, db: AsyncSession = Depends(get_db)):
    run = await db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "unknown run")
    if run.status != "held":
        raise HTTPException(409, f"run is {run.status}, not held")
    run = await resolve_approval(db, run, approved=False)
    return _run_payload(run)


@app.get("/runs")
async def list_runs(db: AsyncSession = Depends(get_db)):
    runs = (await db.execute(select(Run).order_by(Run.created_at.desc()))).scalars().all()
    return [
        {"id": r.id, "intent": r.intent, "status": r.status, "summary": r.summary, "steps": r.steps}
        for r in runs
    ]


@app.get("/runs/{run_id}")
async def get_run(run_id: str, db: AsyncSession = Depends(get_db)):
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
async def list_audit(db: AsyncSession = Depends(get_db)):
    events = (
        (await db.execute(select(AuditEvent).order_by(AuditEvent.at.desc()).limit(200))).scalars().all()
    )
    return [
        {"run_id": e.run_id, "kind": e.kind, "payload": e.payload, "at": e.at.isoformat()}
        for e in events
    ]
