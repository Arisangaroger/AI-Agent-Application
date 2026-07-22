from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NexusAgent"
    debug: bool = False

    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    use_mock_llm: bool = True  # Demo mode without API key

    # Agent limits
    max_agent_iterations: int = 10
    max_tool_result_chars: int = 8000

    # Memory
    database_url: str = "sqlite+aiosqlite:///./data/nexus.db"
    memory_top_k: int = 5

    # CORS
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
