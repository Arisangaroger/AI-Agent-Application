"""Central orchestrator — routes tasks and coordinates agents."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from app.agents.base import AGENT_CATALOG, BaseAgent, create_agents
from app.config import Settings
from app.core.llm import LLMProvider
from app.core.memory import MemoryStore
from app.models.schemas import (
    AgentRole,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TaskRequest,
    TaskResponse,
    ToolResult,
)
from app.tools.registry import ToolRegistry, create_default_registry


class Orchestrator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMProvider(settings)
        self.registry = create_default_registry()
        self.memory = MemoryStore()
        self.agents = create_agents(self.llm, self.registry)

    async def initialize(self) -> None:
        await self.memory.initialize()

    def list_agents(self) -> list:
        return list(AGENT_CATALOG.values())

    def list_tools(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description}
            for t in self.registry.list_tools()
        ]

    def _select_agent(
        self, message: str, preferred: AgentRole | None = None
    ) -> BaseAgent:
        if preferred and preferred != AgentRole.ORCHESTRATOR:
            for agent in self.agents:
                if agent.role == preferred:
                    return agent

        scores = [(agent, agent.should_handle(message)) for agent in self.agents]
        scores.sort(key=lambda x: x[1], reverse=True)
        best_agent, best_score = scores[0]

        if best_score < 0.2:
            return scores[1][0] if len(scores) > 1 else best_agent
        return best_agent

    async def _build_history(self, session_id: str) -> list[dict[str, str]]:
        messages = await self.memory.get_messages(session_id, limit=20)
        history = []
        for msg in messages:
            if msg.role in (MessageRole.USER, MessageRole.ASSISTANT):
                history.append({"role": msg.role.value, "content": msg.content})
        return history

    async def process(self, request: TaskRequest) -> TaskResponse:
        session_id = await self.memory.get_or_create_session(request.session_id)
        await self.memory.add_message(session_id, MessageRole.USER, request.message)

        agent = self._select_agent(request.message, request.preferred_agent)
        history = await self._build_history(session_id)

        memories = await self.memory.recall_memory(
            session_id, request.message, self.settings.memory_top_k
        )
        enriched_message = request.message
        if memories:
            context = "\n".join(f"- {m}" for m in memories)
            enriched_message = f"Relevant context:\n{context}\n\nUser request: {request.message}"

        response, tool_results = await agent.run(
            enriched_message, history, self.settings.max_agent_iterations
        )

        await self.memory.add_message(
            session_id, MessageRole.ASSISTANT, response, agent=agent.role
        )
        await self.memory.update_last_agent(session_id, agent.role)
        await self.memory.store_memory(session_id, f"Q: {request.message}\nA: {response[:200]}")

        return TaskResponse(
            session_id=session_id,
            response=response,
            agents_used=[agent.role],
            tool_calls=tool_results,
        )

    async def process_stream(self, request: TaskRequest) -> AsyncIterator[str]:
        session_id = await self.memory.get_or_create_session(request.session_id)
        await self.memory.add_message(session_id, MessageRole.USER, request.message)

        agent = self._select_agent(request.message, request.preferred_agent)
        history = await self._build_history(session_id)

        full_response = ""
        tool_results: list[ToolResult] = []

        async for event in agent.run_stream(
            request.message, history, self.settings.max_agent_iterations
        ):
            if event.type == StreamEventType.TOKEN:
                full_response += event.data.get("content", "")
            yield f"data: {event.model_dump_json()}\n\n"

        if full_response:
            await self.memory.add_message(
                session_id, MessageRole.ASSISTANT, full_response, agent=agent.role
            )
            await self.memory.update_last_agent(session_id, agent.role)
            await self.memory.store_memory(
                session_id, f"Q: {request.message}\nA: {full_response[:200]}"
            )

        done_event = StreamEvent(
            type=StreamEventType.DONE,
            data={
                "session_id": session_id,
                "agent": agent.role.value,
                "response": full_response,
            },
        )
        yield f"data: {done_event.model_dump_json()}\n\n"
