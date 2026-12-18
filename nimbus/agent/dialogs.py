"""Database-backed request lifecycle and atomic publication of complete turns."""

from datetime import timedelta
from uuid import UUID, uuid4

from pydantic import BaseModel
from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.orm import aliased

from nimbus.agent.proposals import PendingProposal, ProposalInput, Proposals
from nimbus.storage.models import ChatRequest, Dialog, MemoryFact, Message


class Busy(Exception):
    pass


class Expired(Exception):
    pass


class Turn(BaseModel):
    request_id: UUID
    question: str
    answer: str


async def expire(conn: AsyncConnection, *scope) -> None:
    await conn.execute(update(ChatRequest).where(
        *scope, ChatRequest.status == "running", ChatRequest.deadline <= func.clock_timestamp(),
    ).values(status="timed_out", outcome="timed_out", finished_at=func.clock_timestamp()))


async def request_state(engine: AsyncEngine, owner: str, request_id: UUID) -> dict | None:
    scope = (ChatRequest.user_id == owner, ChatRequest.request_id == request_id)
    async with engine.begin() as conn:
        await expire(conn, *scope)
        row = (await conn.execute(select(ChatRequest.__table__).where(*scope))).mappings().first()
        return dict(row) if row else None


class DialogStore:
    def __init__(self, engine: AsyncEngine, owner: str, dialog_id: str):
        self.engine = engine
        self.owner = owner
        self.dialog_id = dialog_id
        self.proposals = Proposals(engine, owner, dialog_id)
        self.scope = (ChatRequest.user_id == owner, ChatRequest.dialog_id == dialog_id)

    async def start(self, timeout: float) -> UUID:
        async with self.engine.begin() as conn:
            await conn.execute(insert(Dialog).values(
                user_id=self.owner, dialog_id=self.dialog_id,
            ).on_conflict_do_nothing())
            await expire(conn, *self.scope)
            request_id = await conn.scalar(insert(ChatRequest).values(
                request_id=uuid4(), user_id=self.owner, dialog_id=self.dialog_id,
                status="running", started_at=func.clock_timestamp(),
                deadline=func.clock_timestamp() + timedelta(seconds=timeout),
            ).on_conflict_do_nothing().returning(ChatRequest.request_id))
            if request_id is None:
                raise Busy
            return request_id

    async def history(self, limit: int, *, for_model: bool = False) -> list[Turn]:
        question, answer = aliased(Message), aliased(Message)
        statement = (
            select(ChatRequest.request_id, question.text.label("question"), answer.text.label("answer"))
            .join(question, question.request_id == ChatRequest.request_id)
            .join(answer, answer.request_id == ChatRequest.request_id)
            .where(*self.scope, ChatRequest.status == "completed",
                   question.role == "user", answer.role == "assistant")
            .order_by(ChatRequest.started_at.desc()).limit(limit)
        )
        if for_model:
            # A prior reply can quote a fact which has since been replaced or deleted.
            cutoff = select(func.max(MemoryFact.changed_at)).where(
                MemoryFact.user_id == self.owner, MemoryFact.version > 1,
            ).scalar_subquery()
            statement = statement.where(or_(cutoff.is_(None), ChatRequest.started_at > cutoff))
        async with self.engine.connect() as conn:
            rows = (await conn.execute(statement)).mappings().all()
            return [Turn.model_validate(row) for row in reversed(rows)]

    async def stop(self, request_id: UUID, status: str, outcome: str) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(update(ChatRequest).where(
                *self.scope, ChatRequest.request_id == request_id, ChatRequest.status == "running"
            ).values(status=status, outcome=outcome, finished_at=func.clock_timestamp()))

    async def publish(
        self, turn: Turn, outcome: str, draft: ProposalInput | None,
    ) -> PendingProposal | None:
        async with self.engine.begin() as conn:
            saved = await conn.scalar(update(ChatRequest).where(
                *self.scope, ChatRequest.request_id == turn.request_id,
                ChatRequest.status == "running", ChatRequest.deadline > func.clock_timestamp(),
            ).values(status="completed", outcome=outcome, finished_at=func.clock_timestamp())
              .returning(ChatRequest.request_id))
            if not saved:
                raise Expired
            proposal = await self.proposals.prepare_in(conn, draft) if draft else None
            await conn.execute(insert(Message), [
                {"request_id": saved, "role": "user", "text": turn.question},
                {"request_id": saved, "role": "assistant", "text": turn.answer},
            ])
            return proposal
