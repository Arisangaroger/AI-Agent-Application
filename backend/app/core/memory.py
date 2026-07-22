"""Persistent memory: conversation history and semantic recall."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

import aiosqlite

from app.models.schemas import AgentRole, ChatMessage, MessageRole, SessionInfo


class MemoryStore:
    def __init__(self, db_path: str = "./data/nexus.db"):
        self.db_path = db_path

    async def initialize(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_agent TEXT
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    agent TEXT,
                    tool_name TEXT,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    content TEXT NOT NULL,
                    embedding TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
            """)
            await db.commit()

    async def create_session(self, title: str = "New Conversation") -> str:
        session_id = str(uuid.uuid4())
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO sessions (id, title, created_at) VALUES (?, ?, ?)",
                (session_id, title, datetime.utcnow().isoformat()),
            )
            await db.commit()
        return session_id

    async def get_or_create_session(self, session_id: str | None) -> str:
        if session_id:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute(
                    "SELECT id FROM sessions WHERE id = ?", (session_id,)
                ) as cursor:
                    if await cursor.fetchone():
                        return session_id
        return await self.create_session()

    async def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        agent: AgentRole | None = None,
        tool_name: str | None = None,
    ) -> ChatMessage:
        msg = ChatMessage(role=role, content=content, agent=agent, tool_name=tool_name)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT INTO messages (id, session_id, role, content, agent, tool_name, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(uuid.uuid4()),
                    session_id,
                    role.value,
                    content,
                    agent.value if agent else None,
                    tool_name,
                    msg.timestamp.isoformat(),
                ),
            )
            if role == MessageRole.USER:
                title = content[:60] + ("..." if len(content) > 60 else "")
                await db.execute(
                    "UPDATE sessions SET title = ? WHERE id = ? AND title = 'New Conversation'",
                    (title, session_id),
                )
            await db.commit()
        return msg

    async def get_messages(self, session_id: str, limit: int = 50) -> list[ChatMessage]:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """SELECT role, content, agent, tool_name, timestamp
                   FROM messages WHERE session_id = ?
                   ORDER BY timestamp ASC LIMIT ?""",
                (session_id, limit),
            ) as cursor:
                rows = await cursor.fetchall()

        return [
            ChatMessage(
                role=MessageRole(r[0]),
                content=r[1],
                agent=AgentRole(r[2]) if r[2] else None,
                tool_name=r[3],
                timestamp=datetime.fromisoformat(r[4]),
            )
            for r in rows
        ]

    async def list_sessions(self, limit: int = 20) -> list[SessionInfo]:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """SELECT s.id, s.title, s.created_at, s.last_agent,
                          COUNT(m.id) as msg_count
                   FROM sessions s
                   LEFT JOIN messages m ON s.id = m.session_id
                   GROUP BY s.id
                   ORDER BY s.created_at DESC LIMIT ?""",
                (limit,),
            ) as cursor:
                rows = await cursor.fetchall()

        return [
            SessionInfo(
                id=r[0],
                title=r[1],
                created_at=datetime.fromisoformat(r[2]),
                last_agent=AgentRole(r[3]) if r[3] else None,
                message_count=r[4],
            )
            for r in rows
        ]

    async def update_last_agent(self, session_id: str, agent: AgentRole) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE sessions SET last_agent = ? WHERE id = ?",
                (agent.value, session_id),
            )
            await db.commit()

    async def store_memory(self, session_id: str, content: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO memory_entries (id, session_id, content, created_at) VALUES (?, ?, ?, ?)",
                (str(uuid.uuid4()), session_id, content, datetime.utcnow().isoformat()),
            )
            await db.commit()

    async def recall_memory(self, session_id: str, query: str, top_k: int = 5) -> list[str]:
        """Simple keyword-based recall (production would use embeddings)."""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT content FROM memory_entries WHERE session_id = ? ORDER BY created_at DESC",
                (session_id,),
            ) as cursor:
                rows = await cursor.fetchall()

        query_words = set(query.lower().split())
        scored: list[tuple[int, str]] = []
        for (content,) in rows:
            content_words = set(content.lower().split())
            overlap = len(query_words & content_words)
            if overlap > 0:
                scored.append((overlap, content))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:top_k]]

    async def delete_session(self, session_id: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            await db.execute("DELETE FROM memory_entries WHERE session_id = ?", (session_id,))
            cursor = await db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            await db.commit()
            return cursor.rowcount > 0
