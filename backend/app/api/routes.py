"""API route definitions."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app import __version__
from app.config import get_settings
from app.state import orchestrator
from app.models.schemas import (
    AgentInfo,
    HealthResponse,
    SessionInfo,
    TaskRequest,
    TaskResponse,
)

router = APIRouter()
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        version=__version__,
        mock_mode=orchestrator.llm.is_mock,
        agents_available=len(orchestrator.agents),
    )


@router.get("/agents", response_model=list[AgentInfo])
async def list_agents():
    return orchestrator.list_agents()


@router.get("/tools")
async def list_tools():
    return orchestrator.list_tools()


@router.post("/chat", response_model=TaskResponse)
async def chat(request: TaskRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    return await orchestrator.process(request)


@router.post("/chat/stream")
async def chat_stream(request: TaskRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    async def event_generator():
        async for chunk in orchestrator.process_stream(request):
            yield chunk

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sessions", response_model=list[SessionInfo])
async def list_sessions():
    return await orchestrator.memory.list_sessions()


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    messages = await orchestrator.memory.get_messages(session_id)
    return [
        {
            "role": m.role.value,
            "content": m.content,
            "agent": m.agent.value if m.agent else None,
            "tool_name": m.tool_name,
            "timestamp": m.timestamp.isoformat(),
        }
        for m in messages
    ]


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    deleted = await orchestrator.memory.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}


@router.post("/sessions")
async def create_session():
    session_id = await orchestrator.memory.create_session()
    return {"session_id": session_id}
