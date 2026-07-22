from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    CODER = "coder"
    PLANNER = "planner"
    WRITER = "writer"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class AgentStatus(str, Enum):
    IDLE = "idle"
    THINKING = "thinking"
    USING_TOOL = "using_tool"
    COMPLETED = "completed"
    ERROR = "error"


class ChatMessage(BaseModel):
    role: MessageRole
    content: str
    agent: AgentRole | None = None
    tool_name: str | None = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    result: str
    success: bool = True


class AgentInfo(BaseModel):
    role: AgentRole
    name: str
    description: str
    capabilities: list[str]
    icon: str
    color: str


class TaskRequest(BaseModel):
    message: str
    session_id: str | None = None
    preferred_agent: AgentRole | None = None
    stream: bool = True


class TaskResponse(BaseModel):
    session_id: str
    response: str
    agents_used: list[AgentRole]
    tool_calls: list[ToolResult]
    plan_steps: list[str] = Field(default_factory=list)


class StreamEventType(str, Enum):
    AGENT_START = "agent_start"
    AGENT_THINKING = "agent_thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOKEN = "token"
    PLAN = "plan"
    AGENT_COMPLETE = "agent_complete"
    DONE = "done"
    ERROR = "error"


class StreamEvent(BaseModel):
    type: StreamEventType
    data: dict[str, Any] = Field(default_factory=dict)


class SessionInfo(BaseModel):
    id: str
    title: str
    created_at: datetime
    message_count: int
    last_agent: AgentRole | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    mock_mode: bool
    agents_available: int
