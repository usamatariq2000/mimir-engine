from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Engine configuration. Everything model-related is env-swappable so the
    LLM provider is a deployment decision, never a code change."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://mimir:mimir@localhost:5433/mimir"
    redis_url: str = "redis://localhost:6381/0"

    llm_model: str = "ollama/qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"

    # Agent guardrails
    max_agent_steps: int = 20
    tool_timeout_s: float = 15.0

    # Auth (dev default; override JWT_SECRET in .env for anything real)
    jwt_secret: str = "dev-only-change-me-in-production"
    jwt_expiry_hours: int = 168  # 7 days
    vault_key: str = ""  # falls back to jwt_secret in dev; set a strong value in prod


settings = Settings()
