"""Durable ticket proposals. No model or tool has access to confirmation."""

from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession

from nimbus.domain.tickets import TicketCreate, TicketResult
from nimbus.storage.models import Proposal


class ProposalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft: TicketCreate
    replaces: UUID | None = None


class PendingProposal(BaseModel):
    dialog_id: str
    proposal_id: UUID
    payload_hash: str
    draft: TicketCreate


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class Proposals:
    """All queries are scoped to one authenticated user and dialog."""

    def __init__(self, engine: AsyncEngine, user_id: str, dialog_id: str):
        self.engine = engine
        self.user_id = user_id
        self.dialog_id = dialog_id
        self.scope = (Proposal.user_id == user_id, Proposal.dialog_id == dialog_id)

    async def pending(self) -> PendingProposal | None:
        async with AsyncSession(self.engine) as db:
            row = await db.scalar(select(Proposal).where(*self.scope, Proposal.status == "pending"))
            if row is None:
                return None
            return PendingProposal(
                dialog_id=row.dialog_id, proposal_id=row.proposal_id,
                payload_hash=row.payload_hash, draft=TicketCreate.model_validate(row.payload),
            )

    async def prepare(self, data: ProposalInput) -> PendingProposal:
        async with self.engine.begin() as conn:
            return await self.prepare_in(conn, data)

    async def prepare_in(self, conn: AsyncConnection, data: ProposalInput) -> PendingProposal:
        proposal = PendingProposal(
            dialog_id=self.dialog_id, proposal_id=uuid4(),
            payload_hash=data.draft.fingerprint(), draft=data.draft,
        )
        if data.replaces is not None:
            # An edit racing confirmation can only replace a still-pending version.
            replaced = await conn.scalar(
                update(Proposal).where(
                    *self.scope, Proposal.proposal_id == data.replaces,
                    Proposal.status == "pending",
                ).values(status="superseded").returning(Proposal.proposal_id)
            )
            if replaced is None:
                raise Conflict
        created = await conn.scalar(
            insert(Proposal).values(
                proposal_id=proposal.proposal_id, user_id=self.user_id,
                dialog_id=self.dialog_id, payload=data.draft.model_dump(),
                payload_hash=proposal.payload_hash, status="pending",
            ).on_conflict_do_nothing().returning(Proposal.proposal_id)
        )
        if created is None:
            raise Conflict
        return proposal

    async def confirm(self, proposal_id: UUID, digest: str) -> TicketCreate | TicketResult:
        """Commit consent before any HTTP operation, even if the reply is later lost."""
        async with AsyncSession(self.engine) as db, db.begin():
            row = await db.scalar(
                select(Proposal).where(*self.scope, Proposal.proposal_id == proposal_id)
                .with_for_update()
            )
            if row is None:
                raise NotFound
            if row.status == "superseded" or row.payload_hash != digest:
                raise Conflict
            draft = TicketCreate.model_validate(row.payload)
            if draft.fingerprint() != digest:
                raise Conflict
            if row.status == "completed":
                return TicketResult(ticket_id=row.ticket_id)
            row.status = "confirmed"
            return draft

    async def complete(self, proposal_id: UUID, result: TicketResult) -> None:
        async with self.engine.begin() as conn:
            # Concurrent confirmations share a domain idempotency key and ticket ID.
            await conn.execute(
                update(Proposal).where(
                    *self.scope, Proposal.proposal_id == proposal_id,
                    Proposal.status == "confirmed",
                ).values(status="completed", ticket_id=result.ticket_id)
            )
