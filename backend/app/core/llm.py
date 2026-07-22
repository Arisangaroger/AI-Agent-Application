"""LLM provider abstraction with OpenAI and mock fallback."""

from __future__ import annotations

import asyncio
import json
import random
import uuid
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from app.config import Settings
from app.models.schemas import ToolCall


class LLMProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: AsyncOpenAI | None = None

    @property
    def is_mock(self) -> bool:
        return self.settings.use_mock_llm or not self.settings.openai_api_key

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.settings.openai_api_key or "mock",
                base_url=self.settings.openai_base_url,
            )
        return self._client

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> tuple[str, list[ToolCall]]:
        if self.is_mock:
            return await self._mock_chat(messages, tools)

        kwargs: dict[str, Any] = {
            "model": self.settings.openai_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""

        tool_calls: list[ToolCall] = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    )
                )
        return content, tool_calls

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        if self.is_mock:
            content, _ = await self._mock_chat(messages, None)
            for word in content.split():
                yield word + " "
                await asyncio.sleep(0.02)
            return

        stream = await self.client.chat.completions.create(
            model=self.settings.openai_model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    async def _mock_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[str, list[ToolCall]]:
        await asyncio.sleep(0.3)
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )
        system = next(
            (m["content"] for m in messages if m["role"] == "system"),
            "",
        )

        tool_calls: list[ToolCall] = []
        lower = last_user.lower()

        if tools and any(k in lower for k in ("calculate", "compute", "math", "+", "*")):
            expr = self._extract_expression(last_user)
            tool_calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name="calculator",
                    arguments={"expression": expr},
                )
            )
            return "", tool_calls

        if tools and any(k in lower for k in ("search", "find", "research", "look up")):
            tool_calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name="web_search",
                    arguments={"query": last_user[:100]},
                )
            )
            return "", tool_calls

        if tools and any(k in lower for k in ("code", "python", "function", "script")):
            tool_calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name="code_executor",
                    arguments={"code": "print('Hello from NexusAgent!')\nresult = 2 + 2\nprint(f'2 + 2 = {result}')"},
                )
            )
            return "", tool_calls

        if "planner" in system.lower() or "plan" in lower:
            return (
                f"## Execution Plan\n\n"
                f"**Goal:** {last_user}\n\n"
                f"1. **Analyze** — Break down the request and identify key requirements\n"
                f"2. **Research** — Gather relevant information and context\n"
                f"3. **Execute** — Perform the core task with appropriate tools\n"
                f"4. **Validate** — Review output for accuracy and completeness\n"
                f"5. **Deliver** — Present the final result in a clear format\n\n"
                f"*Estimated complexity: {'High' if len(last_user) > 100 else 'Medium'}*"
            ), []

        responses = [
            f"I've analyzed your request: \"{last_user[:80]}{'...' if len(last_user) > 80 else ''}\"\n\n"
            f"Based on my assessment, here's a comprehensive response:\n\n"
            f"The key considerations involve understanding the context, applying domain expertise, "
            f"and delivering actionable insights. In a production environment with an API key configured, "
            f"I would leverage real-time data and advanced reasoning to provide a detailed answer.\n\n"
            f"**Key Points:**\n"
            f"- Request successfully processed by NexusAgent\n"
            f"- Multi-agent orchestration is active\n"
            f"- Configure `OPENAI_API_KEY` in `.env` for full LLM capabilities",
            f"Here's my analysis of \"{last_user[:60]}...\":\n\n"
            f"After careful consideration, I've identified several important aspects:\n\n"
            f"1. **Context Understanding** — The request maps to my expertise area\n"
            f"2. **Approach** — Systematic analysis with tool augmentation where needed\n"
            f"3. **Recommendation** — Proceed with the outlined strategy\n\n"
            f"This response was generated in **demo mode**. Connect an OpenAI API key for enhanced capabilities.",
        ]
        return random.choice(responses), []

    @staticmethod
    def _extract_expression(text: str) -> str:
        import re

        match = re.search(r"[\d\s+\-*/().]+", text)
        return match.group().strip() if match else "2 + 2"
