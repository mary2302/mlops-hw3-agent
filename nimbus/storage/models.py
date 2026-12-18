"""PostgreSQL tables. Service accounts only have access to their own schema."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, String, UniqueConstraint, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Dialog(Base):
    __tablename__ = "dialogs"
    __table_args__ = {"schema": "agent"}

    user_id: Mapped[str] = mapped_column(primary_key=True)
    dialog_id: Mapped[str] = mapped_column(String(128), primary_key=True)


class ChatRequest(Base):
    __tablename__ = "requests"
    __table_args__ = (
        ForeignKeyConstraint(["user_id", "dialog_id"], ["agent.dialogs.user_id", "agent.dialogs.dialog_id"]),
        CheckConstraint("status IN ('running','completed','failed','cancelled','timed_out')",
                        name="request_status"),
        Index("one_running_request", "user_id", "dialog_id", unique=True,
              postgresql_where=text("status = 'running'")),
        Index("dialog_history", "user_id", "dialog_id", "started_at"),
        {"schema": "agent"},
    )

    request_id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[str]
    dialog_id: Mapped[str] = mapped_column(String(128))
    status: Mapped[str]
    outcome: Mapped[str | None]
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    deadline: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user','assistant')", name="message_role"),
        {"schema": "agent"},
    )

    request_id: Mapped[UUID] = mapped_column(ForeignKey("agent.requests.request_id"), primary_key=True)
    role: Mapped[str] = mapped_column(primary_key=True)
    text: Mapped[str]


class MemoryFact(Base):
    __tablename__ = "memory_facts"
    __table_args__ = (
        UniqueConstraint("user_id", "key", name="memory_owner_key"),
        CheckConstraint("version > 0", name="memory_version"),
        CheckConstraint("(value IS NULL) = (deleted_at IS NOT NULL)", name="memory_deleted"),
        {"schema": "agent"},
    )

    memory_id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[str]
    key: Mapped[str] = mapped_column(String(128))
    value: Mapped[str | None]
    version: Mapped[int]
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Proposal(Base):
    __tablename__ = "proposals"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'superseded', 'confirmed', 'completed')",
            name="proposal_status",
        ),
        CheckConstraint(
            "(status = 'completed') = (ticket_id IS NOT NULL)", name="proposal_result"
        ),
        Index("one_pending_proposal", "user_id", "dialog_id", unique=True,
              postgresql_where=text("status = 'pending'")),
        {"schema": "agent"},
    )

    proposal_id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[str]
    dialog_id: Mapped[str] = mapped_column(String(128))
    payload: Mapped[dict] = mapped_column(JSONB)
    payload_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str]
    ticket_id: Mapped[str | None]


class KnowledgeVersion(Base):
    __tablename__ = "knowledge_versions"
    __table_args__ = (
        CheckConstraint("active_version > 0", name="positive_version"),
        {"schema": "agent"},
    )

    document_id: Mapped[str] = mapped_column(primary_key=True)
    active_version: Mapped[int]
    collection: Mapped[str]
    model_digest: Mapped[str] = mapped_column(String(64))


class Account(Base):
    __tablename__ = "accounts"
    __table_args__ = (
        CheckConstraint("storage_used_gib >= 0", name="nonnegative_usage"),
        CheckConstraint("storage_limit_gib >= 0", name="nonnegative_limit"),
        {"schema": "domain"},
    )

    tenant_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    plan: Mapped[str]
    region: Mapped[str]
    storage_used_gib: Mapped[int]
    storage_limit_gib: Mapped[int]


class Identity(Base):
    __tablename__ = "identities"
    __table_args__ = (
        UniqueConstraint("user_id", "tenant_id", name="identity_owner"),
        CheckConstraint("role IN ('user', 'operator')", name="valid_role"),
        {"schema": "domain"},
    )

    user_id: Mapped[str] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("domain.accounts.tenant_id"))
    role: Mapped[str]


class ServiceStatus(Base):
    __tablename__ = "service_statuses"
    __table_args__ = (
        CheckConstraint(
            "status IN ('operational', 'degraded', 'outage')", name="valid_service_status"
        ),
        {"schema": "domain"},
    )

    service_id: Mapped[str] = mapped_column(primary_key=True)
    region: Mapped[str] = mapped_column(primary_key=True)
    status: Mapped[str]
    incident_id: Mapped[str | None]
    description: Mapped[str]


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        ForeignKeyConstraint(
            ["user_id", "tenant_id"],
            ["domain.identities.user_id", "domain.identities.tenant_id"],
            name="ticket_owner",
        ),
        UniqueConstraint("user_id", "idempotency_key", name="ticket_operation"),
        CheckConstraint(
            "(idempotency_key IS NULL) = (payload_hash IS NULL)", name="ticket_operation_pair"
        ),
        CheckConstraint("priority IN ('P1', 'P2', 'P3')", name="valid_priority"),
        {"schema": "domain"},
    )

    ticket_id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[str]
    tenant_id: Mapped[str]
    service_id: Mapped[str]
    subject: Mapped[str]
    description: Mapped[str]
    priority: Mapped[str]
    status: Mapped[str]
    idempotency_key: Mapped[str | None] = mapped_column(String(128))
    payload_hash: Mapped[str | None] = mapped_column(String(64))
