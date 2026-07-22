"""Tests for NexusAgent tools and orchestrator."""

import pytest

from app.config import Settings
from app.core.orchestrator import Orchestrator
from app.models.schemas import TaskRequest
from app.tools.registry import CalculatorTool, TextAnalyzerTool, create_default_registry


@pytest.fixture
def settings():
    return Settings(use_mock_llm=True)


@pytest.fixture
async def orchestrator(settings):
    orch = Orchestrator(settings)
    await orch.initialize()
    return orch


@pytest.mark.asyncio
async def test_calculator_tool():
    calc = CalculatorTool()
    result = await calc.execute(expression="(2 + 3) * 4")
    assert "20" in result


@pytest.mark.asyncio
async def test_text_analyzer_tool():
    analyzer = TextAnalyzerTool()
    result = await analyzer.execute(text="Hello world. This is a test.")
    assert "Words: 6" in result


@pytest.mark.asyncio
async def test_tool_registry():
    registry = create_default_registry()
    tools = registry.list_tools()
    assert len(tools) >= 6
    schemas = registry.get_schemas()
    assert all(s["type"] == "function" for s in schemas)


@pytest.mark.asyncio
async def test_agent_selection(orchestrator):
    agent = orchestrator._select_agent("calculate 2 + 2")
    assert agent.role.value == "analyst"

    agent = orchestrator._select_agent("search for AI agents")
    assert agent.role.value == "researcher"

    agent = orchestrator._select_agent("write a python function")
    assert agent.role.value == "coder"


@pytest.mark.asyncio
async def test_chat_flow(orchestrator):
    request = TaskRequest(message="Hello, what can you do?")
    response = await orchestrator.process(request)
    assert response.session_id
    assert response.response
    assert len(response.agents_used) >= 1


@pytest.mark.asyncio
async def test_session_management(orchestrator):
    request = TaskRequest(message="Test message")
    response = await orchestrator.process(request)
    sessions = await orchestrator.memory.list_sessions()
    assert any(s.id == response.session_id for s in sessions)

    messages = await orchestrator.memory.get_messages(response.session_id)
    assert len(messages) >= 2
