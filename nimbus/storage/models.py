"""PostgreSQL tables. Service accounts only have access to their own schema."""

from sqlalchemy import CheckConstraint, ForeignKey, ForeignKeyConstraint, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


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
