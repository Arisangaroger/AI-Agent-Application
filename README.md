# NexusAgent

**Multi-Agent AI Orchestration Platform** — coordinate specialized AI agents to solve complex tasks through intelligent routing, tool use, persistent memory, and real-time streaming.

![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="docs/architecture.svg" alt="NexusAgent Architecture" width="700"/>
</p>

## Overview

NexusAgent is a production-ready multi-agent system that demonstrates modern AI agent patterns. Instead of a single monolithic LLM call, NexusAgent **routes tasks to specialized agents**, each equipped with domain-specific tools and system prompts.

### Key Features

- **Multi-Agent Orchestration** — 5 specialized agents (Research, Analyst, Code, Planner, Writer) with intelligent auto-routing
- **Extensible Tool System** — 6 built-in tools (calculator, web search, code executor, datetime, JSON parser, text analyzer)
- **Persistent Memory** — SQLite-backed conversation history with keyword-based semantic recall
- **Real-Time Streaming** — Server-Sent Events (SSE) for token-by-token responses and tool activity
- **Modern Web UI** — React 19 + TypeScript dashboard with dark theme, agent selection, and session management
- **Demo Mode** — Works out of the box without an API key; connect OpenAI for full LLM capabilities
- **Docker Ready** — One-command deployment with docker-compose

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    React Frontend                        │
│         Chat UI · Agent Panel · Session Manager          │
└──────────────────────┬──────────────────────────────────┘
                       │ REST + SSE
┌──────────────────────▼──────────────────────────────────┐
│                   FastAPI Backend                        │
│  ┌─────────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │ Orchestrator │→│  Agents  │→│  Tool Registry   │  │
│  └─────────────┘  └──────────┘  └──────────────────┘  │
│  ┌─────────────┐  ┌──────────┐                          │
│  │ Memory Store │  │ LLM Prov │                          │
│  └─────────────┘  └──────────┘                          │
└─────────────────────────────────────────────────────────┘
```

### Agent Specializations

| Agent | Icon | Tools | Best For |
|-------|------|-------|----------|
| **Research Agent** | 🔍 | web_search, text_analyzer | Information gathering, fact-finding |
| **Analyst Agent** | 📊 | calculator, json_parser | Math, data analysis, statistics |
| **Code Agent** | 💻 | code_executor | Python scripting, debugging |
| **Planner Agent** | 📋 | — | Task decomposition, roadmaps |
| **Writer Agent** | ✍️ | text_analyzer | Content creation, summaries |

## Quick Start

### Prerequisites

- Python 3.12+
- Node.js 20+
- (Optional) OpenAI API key

### 1. Clone & Configure

```bash
git clone https://github.com/yourusername/nexus-agent.git
cd nexus-agent
cp .env.example .env
```

### 2. Start Backend

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python run.py
```

Backend runs at **http://localhost:8000** — API docs at **http://localhost:8000/docs**

### 3. Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at **http://localhost:5173**

### Docker (Alternative)

```bash
docker-compose up --build
```

- Frontend: **http://localhost:3000**
- Backend API: **http://localhost:8000**

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model to use |
| `USE_MOCK_LLM` | `true` | Demo mode without API key |
| `MAX_AGENT_ITERATIONS` | `10` | Max tool-use loops per request |
| `MEMORY_TOP_K` | `5` | Memory recall results |

To enable real LLM responses, set in `.env`:

```env
OPENAI_API_KEY=sk-your-key-here
USE_MOCK_LLM=false
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | System health check |
| `GET` | `/api/agents` | List available agents |
| `GET` | `/api/tools` | List registered tools |
| `POST` | `/api/chat` | Send message (sync) |
| `POST` | `/api/chat/stream` | Send message (SSE stream) |
| `GET` | `/api/sessions` | List conversations |
| `POST` | `/api/sessions` | Create new session |
| `DELETE` | `/api/sessions/{id}` | Delete session |

### Example Request

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Calculate 15% tip on $84.50"}'
```

## Project Structure

```
nexus-agent/
├── backend/
│   ├── app/
│   │   ├── agents/        # Specialized agent implementations
│   │   ├── api/           # FastAPI route handlers
│   │   ├── core/          # LLM, memory, orchestrator
│   │   ├── models/        # Pydantic schemas
│   │   └── tools/         # Tool registry & implementations
│   ├── tests/             # Pytest test suite
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx        # Main chat UI
│   │   ├── api.ts         # API client
│   │   └── ...
│   ├── Dockerfile
│   └── package.json
├── docker-compose.yml
├── .env.example
└── LICENSE
```

## Testing

```bash
cd backend
pytest tests/ -v
```

## Extending NexusAgent

### Add a New Tool

```python
# backend/app/tools/registry.py
class MyTool(BaseTool):
    name = "my_tool"
    description = "Does something useful"
    parameters = {
        "type": "object",
        "properties": {"input": {"type": "string"}},
        "required": ["input"],
    }

    async def execute(self, **kwargs) -> str:
        return f"Processed: {kwargs['input']}"

# Register in create_default_registry()
registry.register(MyTool())
```

### Add a New Agent

```python
# backend/app/agents/base.py
class MyAgent(BaseAgent):
    role = AgentRole.RESEARCHER  # or add new role
    tools = ["my_tool"]
    system_prompt = "You are a specialist in..."

    def should_handle(self, message: str) -> float:
        return 0.8 if "keyword" in message.lower() else 0.0
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.12, FastAPI, Pydantic v2, aiosqlite |
| Frontend | React 19, TypeScript, Vite 6 |
| LLM | OpenAI API (with mock fallback) |
| Database | SQLite (async) |
| Deployment | Docker, docker-compose, nginx |

## License

MIT License — see [LICENSE](LICENSE) for details.

---

Built with passion for AI agent systems. Star the repo if you find it useful!
