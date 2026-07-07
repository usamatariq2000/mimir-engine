import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from .config import settings

engine = create_async_engine(settings.database_url, echo=False)
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def _id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    """An operator account. Password is argon2-hashed; the hash never leaves here."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120), default="")
    password_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class System(Base):
    """A coupled external system (7.1). JSON columns keep per-client shape
    flexible, per the scope's data strategy."""

    __tablename__ = "systems"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    name: Mapped[str] = mapped_column(String(120))
    base_url: Mapped[str] = mapped_column(String(500))
    spec_url: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="online")
    auth_type: Mapped[str] = mapped_column(String(20), default="none")  # none|bearer|api_key|basic
    auth_enc: Mapped[str] = mapped_column(Text, default="")  # Fernet-encrypted credential blob
    context: Mapped[dict] = mapped_column(JSON, default=dict)  # {description, glossary} — business grounding
    capabilities: Mapped[dict] = mapped_column(JSON, default=dict)  # knowledge layer (7.7)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Tool(Base):
    """A generated, executable tool (7.2 + 7.3)."""

    __tablename__ = "tools"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    system_id: Mapped[str] = mapped_column(ForeignKey("systems.id"))
    name: Mapped[str] = mapped_column(String(120))
    method: Mapped[str] = mapped_column(String(8))
    path: Mapped[str] = mapped_column(String(300))
    description: Mapped[str] = mapped_column(Text, default="")
    parameters: Mapped[dict] = mapped_column(JSON, default=dict)  # JSON Schema
    permission: Mapped[str] = mapped_column(String(20), default="auto")  # auto | approval
    purpose: Mapped[str] = mapped_column(Text, default="")  # LLM capability analysis


class ChatSession(Base):
    """An ongoing operator conversation — the deck's living context. Messages
    accumulate across turns so the agent reasons WITH history, not from zero."""

    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    messages: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Memory(Base):
    """Distilled durable knowledge (7.7): business facts and operator
    preferences extracted from filed conversations, injected into every
    future system prompt. The brain that grows."""

    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    content: Mapped[str] = mapped_column(Text)
    source_run: Mapped[str | None] = mapped_column(String(12), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Run(Base):
    """One intent → execution record (7.5 + 7.6)."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    session_id: Mapped[str | None] = mapped_column(String(12), nullable=True)
    operator: Mapped[str] = mapped_column(String(200), default="")
    intent: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running|filed|failed|held
    summary: Mapped[str] = mapped_column(Text, default="")
    steps: Mapped[list] = mapped_column(JSON, default=list)
    # held-run state: the conversation is persisted so approval can resume it
    messages: Mapped[list] = mapped_column(JSON, default=list)
    pending: Mapped[list] = mapped_column(JSON, default=list)  # tool calls awaiting a human
    approval_granted: Mapped[bool] = mapped_column(default=False)
    denied: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditEvent(Base):
    """Append-only causal chain (7.8). Never updated, never deleted."""

    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(12), primary_key=True, default=_id)
    run_id: Mapped[str | None] = mapped_column(String(12), nullable=True)
    kind: Mapped[str] = mapped_column(String(40))  # intent|tool_selected|call|response|error|verdict
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
