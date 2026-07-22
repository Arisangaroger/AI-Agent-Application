"""Specialized agent implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from app.core.llm import LLMProvider
from app.models.schemas import (
    AgentInfo,
    AgentRole,
    StreamEvent,
    StreamEventType,
    ToolCall,
    ToolResult,
)
from app.tools.registry import ToolRegistry


AGENT_CATALOG: dict[AgentRole, AgentInfo] = {
    AgentRole.ORCHESTRATOR: AgentInfo(
        role=AgentRole.ORCHESTRATOR,
        name="Orchestrator",
        description="Routes tasks to the best specialized agent and coordinates multi-agent workflows.",
        capabilities=["task routing", "multi-agent coordination", "workflow management"],
        icon="🎯",
        color="#6366f1",
    ),
    AgentRole.RESEARCHER: AgentInfo(
        role=AgentRole.RESEARCHER,
        name="Research Agent",
        description="Gathers information, searches knowledge bases, and synthesizes findings.",
        capabilities=["web search", "information synthesis", "fact gathering"],
        icon="🔍",
        color="#0ea5e9",
    ),
    AgentRole.ANALYST: AgentInfo(
        role=AgentRole.ANALYST,
        name="Analyst Agent",
        description="Analyzes data, performs calculations, and extracts insights.",
        capabilities=["calculations", "text analysis", "data interpretation"],
        icon="📊",
        color="#8b5cf6",
    ),
    AgentRole.CODER: AgentInfo(
        role=AgentRole.CODER,
        name="Code Agent",
        description="Writes, executes, and debugs code in a safe sandbox environment.",
        capabilities=["python execution", "code generation", "debugging"],
        icon="💻",
        color="#10b981",
    ),
    AgentRole.PLANNER: AgentInfo(
        role=AgentRole.PLANNER,
        name="Planner Agent",
        description="Breaks complex tasks into structured step-by-step execution plans.",
        capabilities=["task decomposition", "strategy planning", "priority ordering"],
        icon="📋",
        color="#f59e0b",
    ),
    AgentRole.WRITER: AgentInfo(
        role=AgentRole.WRITER,
        name="Writer Agent",
        description="Crafts polished content, summaries, and documentation.",
        capabilities=["content writing", "summarization", "formatting"],
        icon="✍️",
        color="#ec4899",
    ),
}


class BaseAgent(ABC):
    role: AgentRole
    system_prompt: str
    tools: list[str]

    def __init__(self, llm: LLMProvider, registry: ToolRegistry):
        self.llm = llm
        self.registry = registry

    @property
    def info(self) -> AgentInfo:
        return AGENT_CATALOG[self.role]

    @abstractmethod
    def should_handle(self, message: str) -> float:
        """Return confidence score 0-1 for handling this message."""
        ...

    async def run(
        self,
        message: str,
        history: list[dict[str, str]],
        max_iterations: int = 5,
    ) -> tuple[str, list[ToolResult]]:
        messages = [{"role": "system", "content": self.system_prompt}, *history]
        messages.append({"role": "user", "content": message})

        all_tool_results: list[ToolResult] = []
        schemas = self.registry.get_schemas(self.tools) if self.tools else None

        for _ in range(max_iterations):
            content, tool_calls = await self.llm.chat(messages, tools=schemas)

            if not tool_calls:
                return content, all_tool_results

            messages.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": str(tc.arguments)},
                    }
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                result = await self.registry.execute(tc)
                all_tool_results.append(result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result.result,
                })

        return "Max iterations reached.", all_tool_results

    async def run_stream(
        self,
        message: str,
        history: list[dict[str, str]],
        max_iterations: int = 5,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            type=StreamEventType.AGENT_START,
            data={"agent": self.role.value, "name": self.info.name, "icon": self.info.icon},
        )

        messages = [{"role": "system", "content": self.system_prompt}, *history]
        messages.append({"role": "user", "content": message})

        all_tool_results: list[ToolResult] = []
        schemas = self.registry.get_schemas(self.tools) if self.tools else None

        for iteration in range(max_iterations):
            yield StreamEvent(
                type=StreamEventType.AGENT_THINKING,
                data={"agent": self.role.value, "iteration": iteration + 1},
            )

            content, tool_calls = await self.llm.chat(messages, tools=schemas)

            if tool_calls:
                for tc in tool_calls:
                    yield StreamEvent(
                        type=StreamEventType.TOOL_CALL,
                        data={"name": tc.name, "arguments": tc.arguments, "agent": self.role.value},
                    )
                    result = await self.registry.execute(tc)
                    all_tool_results.append(result)
                    yield StreamEvent(
                        type=StreamEventType.TOOL_RESULT,
                        data={"name": tc.name, "result": result.result[:500], "success": result.success},
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result.result,
                    })
                continue

            async for token in self.llm.stream_chat(messages):
                yield StreamEvent(type=StreamEventType.TOKEN, data={"content": token})

            yield StreamEvent(
                type=StreamEventType.AGENT_COMPLETE,
                data={"agent": self.role.value, "tool_count": len(all_tool_results)},
            )
            return

        yield StreamEvent(type=StreamEventType.ERROR, data={"message": "Max iterations reached"})


class ResearchAgent(BaseAgent):
    role = AgentRole.RESEARCHER
    tools = ["web_search", "text_analyzer", "datetime"]
    system_prompt = (
        "You are a Research Agent in the NexusAgent system. "
        "Your job is to gather information, search for relevant data, and synthesize findings. "
        "Use web_search for information gathering and text_analyzer for content analysis. "
        "Always cite your sources and provide structured, factual responses."
    )

    def should_handle(self, message: str) -> float:
        keywords = ["search", "find", "research", "what is", "who is", "explain", "tell me about", "look up"]
        lower = message.lower()
        return min(1.0, sum(0.3 for k in keywords if k in lower))


class AnalystAgent(BaseAgent):
    role = AgentRole.ANALYST
    tools = ["calculator", "text_analyzer", "json_parser"]
    system_prompt = (
        "You are an Analyst Agent in the NexusAgent system. "
        "You perform calculations, analyze text and data, and extract meaningful insights. "
        "Use the calculator for math, text_analyzer for text stats, and json_parser for JSON data. "
        "Present findings with clear metrics and conclusions."
    )

    def should_handle(self, message: str) -> float:
        keywords = ["calculate", "analyze", "compute", "compare", "statistics", "math", "data", "json"]
        lower = message.lower()
        score = sum(0.25 for k in keywords if k in lower)
        if any(c in message for c in "+-*/="):
            score += 0.4
        return min(1.0, score)


class CodeAgent(BaseAgent):
    role = AgentRole.CODER
    tools = ["code_executor", "json_parser"]
    system_prompt = (
        "You are a Code Agent in the NexusAgent system. "
        "You write, execute, and debug Python code in a sandboxed environment. "
        "Use code_executor to run code and verify results. "
        "Write clean, well-commented code and explain your approach."
    )

    def should_handle(self, message: str) -> float:
        keywords = ["code", "python", "function", "script", "program", "implement", "debug", "run"]
        lower = message.lower()
        return min(1.0, sum(0.3 for k in keywords if k in lower))


class PlannerAgent(BaseAgent):
    role = AgentRole.PLANNER
    tools = []
    system_prompt = (
        "You are a Planner Agent in the NexusAgent system. "
        "You break complex tasks into clear, actionable step-by-step plans. "
        "Each step should be specific, measurable, and ordered by dependency. "
        "Include time estimates and identify potential risks or blockers."
    )

    def should_handle(self, message: str) -> float:
        keywords = ["plan", "steps", "how to", "strategy", "roadmap", "break down", "organize"]
        lower = message.lower()
        return min(1.0, sum(0.35 for k in keywords if k in lower))


class WriterAgent(BaseAgent):
    role = AgentRole.WRITER
    tools = ["text_analyzer"]
    system_prompt = (
        "You are a Writer Agent in the NexusAgent system. "
        "You craft polished content including summaries, documentation, emails, and reports. "
        "Adapt your tone and format to the request. Use text_analyzer to optimize content length."
    )

    def should_handle(self, message: str) -> float:
        keywords = ["write", "draft", "summarize", "document", "email", "report", "compose", "rewrite"]
        lower = message.lower()
        return min(1.0, sum(0.3 for k in keywords if k in lower))


def create_agents(llm: LLMProvider, registry: ToolRegistry) -> list[BaseAgent]:
    return [
        ResearchAgent(llm, registry),
        AnalystAgent(llm, registry),
        CodeAgent(llm, registry),
        PlannerAgent(llm, registry),
        WriterAgent(llm, registry),
    ]
