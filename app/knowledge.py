"""Knowledge Layer (7.7) — retrieval-augmented self-knowledge.

THE TECHNIQUE (RAG — Lewis et al. 2020, "Retrieval-Augmented Generation"):
an LLM only "knows" two things: what's baked into its weights (pretraining)
and what's in its context window right now. Our model has never seen Mimir,
so questions like "what is this system?" hit a void. The naive fix — paste
everything into every prompt — explodes token cost and drowns the model.

RAG solves both: knowledge lives OUTSIDE the model as embedded chunks; at
question time we embed the query, find the few chunks whose vectors point
the same direction (cosine similarity), and inject ONLY those. The model
gets exactly the knowledge it needs, in ~500 tokens instead of ~50,000.

Storage note: embeddings live as JSON arrays and similarity runs in Python —
honest and fast at our scale (hundreds of chunks). The production upgrade is
pgvector (an ANN index inside Postgres); same math, sublinear search.
"""

import json
import math

import litellm
from sqlalchemy import JSON, String, Text, delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from .config import settings
from .db import Base, System, Tool, _id

EMBED_MODEL = "ollama/nomic-embed-text"


class KnowledgeChunk(Base):
    """One retrievable unit of knowledge. kind: self | system | tool."""

    __tablename__ = "knowledge_chunks"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    kind: Mapped[str] = mapped_column(String(20))
    ref: Mapped[str] = mapped_column(String(60), default="")  # e.g. system id
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(JSON, default=list)


# ── The identity card: Mimir explaining itself, in its own vocabulary. ────
SELF_DOCS = [
    "Mimir (this system) is an AI execution layer: it converts business software "
    "(via their APIs) into TOOLS that an AI operator can execute. Users talk to "
    "Mimir in plain language in the DECK (the command screen); Mimir selects tools, "
    "executes real actions, and records everything.",
    "Vocabulary: a TOOL is one executable capability generated from one API endpoint "
    "(e.g. GET /orders becomes the tool get_orders). A SYSTEM is one coupled piece of "
    "software (one API) — coupling a system means ingesting its spec and machining its "
    "endpoints into tools. A RUN is one executed intent. HELD means a run is paused "
    "waiting for the operator to approve a sensitive action.",
    "Safety model: read-only tools run freely. Write/mutating tools are gated — the run "
    "HOLDS until the human operator approves or denies in the deck. Every step lands in "
    "an append-only AUDIT trail: intent, tool selection, call, response, verdict.",
    "The MONITOR tab of the deck shows live system health (latency pings), the activity "
    "ledger of past runs, and Mimir's learned knowledge (memories distilled from "
    "conversations). The deck's canvas shows systems as nodes that light up while their "
    "tools execute.",
]


async def _embed(text: str) -> list[float]:
    resp = await litellm.aembedding(
        model=EMBED_MODEL, input=[text], api_base=settings.ollama_base_url
    )
    return resp.data[0]["embedding"]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


async def embeddings_available() -> bool:
    try:
        await _embed("ping")
        return True
    except Exception:
        return False


async def index_chunks(db: AsyncSession, kind: str, ref: str, texts: list[str]) -> int:
    """(Re)index a group of chunks: wipe the old set for this ref, embed anew."""
    await db.execute(
        delete(KnowledgeChunk).where(KnowledgeChunk.kind == kind, KnowledgeChunk.ref == ref)
    )
    count = 0
    for t in texts:
        try:
            emb = await _embed(t)
        except Exception:
            emb = []  # indexed without vector → still keyword-findable
        db.add(KnowledgeChunk(kind=kind, ref=ref, content=t, embedding=emb))
        count += 1
    await db.commit()
    return count


async def index_system(db: AsyncSession, system: System, tools: list[Tool]) -> int:
    """Everything worth knowing about one coupled system, as chunks."""
    caps = system.capabilities or {}
    texts = [
        f"Coupled system '{system.name}': {caps.get('system_purpose', 'purpose unknown')}. "
        f"It exposes {len(tools)} tools generated from its API at {system.base_url}."
    ]
    for cap in caps.get("joint_capabilities", []):
        texts.append(f"Joint capability of {system.name}: {cap}")
    for risk in caps.get("risks", []):
        texts.append(f"Operational risk noted for {system.name}: {risk}")
    for t in tools:
        texts.append(
            f"Tool {t.name} (from system {system.name}, {t.method} {t.path}, "
            f"permission: {t.permission}): {t.purpose or t.description or 'no description'}"
        )
    return await index_chunks(db, "system", system.id, texts)


async def index_self(db: AsyncSession) -> int:
    return await index_chunks(db, "self", "mimir", SELF_DOCS)


# ── Semantic routing ──────────────────────────────────────────────────────
# THE TECHNIQUE: before the agent loop, classify the query by comparing its
# embedding against exemplar phrases for each route (a "semantic router").
# Meta-questions ("what is this system?") get answered from knowledge with
# NO tools in reach — removing the small model's compulsion to call them.
# Cost: zero extra LLM calls; we reuse embeddings we already compute.

META_EXEMPLARS = [
    "what is this system about",
    "what can you do, what is your functionality",
    "what do you mean by tools",
    "explain how this platform works",
    "which systems or APIs are connected to you",
    "how does the approval and audit process work",
]
ACTION_EXEMPLARS = [
    "refund the failed payments from yesterday",
    "how many orders are there today",
    "reply to the open support tickets",
    "list the payments that failed this week",
    "cancel the order and notify the customer",
]

_route_cache: dict[str, list[list[float]]] = {}


async def _exemplar_vectors(name: str, phrases: list[str]) -> list[list[float]]:
    if name not in _route_cache:
        _route_cache[name] = [await _embed(p) for p in phrases]
    return _route_cache[name]


async def route(query: str) -> str:
    """'meta' → answer from knowledge, no tools. 'action' → the agent loop."""
    try:
        q = await _embed(query)
        meta = await _exemplar_vectors("meta", META_EXEMPLARS)
        action = await _exemplar_vectors("action", ACTION_EXEMPLARS)
        meta_score = max(_cosine(q, v) for v in meta)
        action_score = max(_cosine(q, v) for v in action)
        return "meta" if meta_score > action_score and meta_score > 0.55 else "action"
    except Exception:
        return "action"  # embeddings down → default to the full agent


async def retrieve(db: AsyncSession, query: str, k: int = 4) -> list[str]:
    """Top-k chunks for this query. Vector search when embeddings exist;
    keyword-overlap fallback keeps it honest when they don't."""
    chunks = (await db.execute(select(KnowledgeChunk))).scalars().all()
    if not chunks:
        return []
    try:
        q = await _embed(query)
        scored = [(c, _cosine(q, c.embedding)) for c in chunks if c.embedding]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c.content for c, score in scored[:k] if score > 0.35]
    except Exception:
        words = set(query.lower().split())
        scored_kw = [(c, len(words & set(c.content.lower().split()))) for c in chunks]
        scored_kw.sort(key=lambda x: x[1], reverse=True)
        return [c.content for c, score in scored_kw[:k] if score > 1]
