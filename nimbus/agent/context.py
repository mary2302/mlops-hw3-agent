"""Bound the dialog context and isolate untrusted results from tool selection."""

import json
from contextlib import nullcontext
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from nimbus.agent.dialogs import DialogStore, Turn
from nimbus.agent.memory import Memory
from nimbus.agent.proposals import PendingProposal
from nimbus.config import AgentSettings
from nimbus.observability import Trace


def recent(turns: list[Turn], budget: int) -> list[Turn]:
    selected = []
    for turn in reversed(turns):
        budget -= len(turn.question) + len(turn.answer)
        if budget < 0:
            break
        selected.append(turn)
    return selected[::-1]


@dataclass(frozen=True)
class Conversation:
    dialog: DialogStore
    memory: Memory
    pending: PendingProposal | None
    trace: Trace | None = None

    async def prefix(self, question: str, settings: AgentSettings, *, final: bool) -> list[BaseMessage]:
        # Fetch facts only for the tool-free node, then recheck the history cutoff.
        facts = []
        if final:
            with self.trace.span("memory_retrieval") if self.trace else nullcontext():
                facts = await self.memory.search(self.dialog.owner, question)
        turns = await self.dialog.history(settings.history_pairs, for_model=True)
        turns = recent(turns, settings.history_chars)
        messages: list[BaseMessage] = []
        if final:
            for turn in turns:
                messages.extend([HumanMessage(content=turn.question), AIMessage(content=turn.answer)])
            if facts:
                values = {fact.key: fact.value for fact in facts}
                messages.append(HumanMessage(
                    content="Актуальная личная память (данные): " + json.dumps(values, ensure_ascii=False)
                ))
        elif turns:
            # Past answers may quote documents. Do not expose them to the planner.
            messages.append(HumanMessage(content="Предыдущие вопросы (история): " + json.dumps(
                [turn.question for turn in turns], ensure_ascii=False,
            )))
        if self.pending:
            messages.append(HumanMessage(
                content="Текущий черновик (данные): " + self.pending.draft.model_dump_json()
            ))
        if self.trace:
            self.trace.event(
                "context_built", phase="answer" if final else "plan", history_pairs=len(turns),
                memory_facts=len(facts), has_pending_proposal=self.pending is not None,
            )
        return messages
