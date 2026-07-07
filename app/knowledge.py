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
from .self_knowledge import ALL_CHUNKS

EMBED_MODEL = "ollama/nomic-embed-text"


class KnowledgeChunk(Base):
    """One retrievable unit of knowledge. kind: self | system | tool."""

    __tablename__ = "knowledge_chunks"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    kind: Mapped[str] = mapped_column(String(20))
    ref: Mapped[str] = mapped_column(String(60), default="")  # e.g. system id
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(JSON, default=list)


SELF_DOCS = ALL_CHUNKS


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
    ctx = system.context or {}
    if ctx.get("description"):
        texts.append(f"Business context for {system.name}: {ctx['description']}")
    for term, meaning in (ctx.get("glossary") or {}).items():
        texts.append(f"In {system.name}, the term '{term}' means: {meaning}")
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
    "what does this button do",
    "what is the button in the header",
    "how do I replay the tutorial or start a new session",
    "what does the landing page or deck look like",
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


# Below this, a query resembles neither a question about Mimir nor an action
# request — it is out of scope, and the harness refuses it.
OFFTOPIC_FLOOR = 0.45


async def route(query: str) -> str:
    """'meta' → knowledge answer (no tools). 'action' → agent loop.
    'offtopic' → out of scope, caller returns the safe refusal."""
    try:
        q = await _embed(query)
        meta = await _exemplar_vectors("meta", META_EXEMPLARS)
        action = await _exemplar_vectors("action", ACTION_EXEMPLARS)
        meta_score = max(_cosine(q, v) for v in meta)
        action_score = max(_cosine(q, v) for v in action)
        if max(meta_score, action_score) < OFFTOPIC_FLOOR:
            return "offtopic"
        return "meta" if meta_score >= action_score else "action"
    except Exception:
        return "action"  # embeddings down → default to the full agent


# Grounding floor: the top chunk must clear this cosine score or we treat the
# query as UNGROUNDED and refuse to answer from the model's imagination.
# Calibrated empirically (see AGENTS.md); ~0.55 separates real matches from noise.
GROUNDING_FLOOR = 0.58


async def retrieve_scored(db: AsyncSession, query: str, k: int = 6) -> list[tuple[str, float]]:
    """Chunks with their cosine scores, best first. Empty list if none embedded."""
    chunks = (await db.execute(select(KnowledgeChunk))).scalars().all()
    if not chunks:
        return []
    try:
        q = await _embed(query)
        scored = [(c.content, _cosine(q, c.embedding)) for c in chunks if c.embedding]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
    except Exception:
        return []


async def grounded_context(db: AsyncSession, query: str, k: int = 5):
    """The harness core. Returns (chunks, grounded). grounded is False when the
    best match falls below the floor — the caller MUST then refuse rather than
    let the model invent an answer. This is code, not a prompt instruction."""
    scored = await retrieve_scored(db, query, k)
    if not scored:
        # embeddings unreachable → keyword fallback, conservatively ungrounded
        return await retrieve(db, query, k), False
    grounded = scored[0][1] >= GROUNDING_FLOOR
    return [c for c, sc in scored if sc >= GROUNDING_FLOOR - 0.1], grounded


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
