"""
Application configuration loaded from environment variables / .env file.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All tuneable knobs for the Reasoning Agent.
    Values are read from environment variables or the .env file at the
    project root.  Variable names are case-insensitive.
    """

    # ------------------------------------------------------------------ #
    # LLM provider
    # ------------------------------------------------------------------ #
    groq_api_key: str

    # Groq model to use — qwen3.8-27b is the best reasoning model available
    groq_model: str = "qwen/qwen3.8-27b"

    # Temperature for planner / executor (0 = deterministic, better for math)
    llm_temperature: float = 0.0

    # ------------------------------------------------------------------ #
    # Agent behaviour
    # ------------------------------------------------------------------ #
    # Maximum number of plan-execute-verify retries before marking "failed"
    max_retries: int = 3

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    log_level: str = "INFO"
    log_dir: str = "logs"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# Singleton — import this everywhere
settings = Settings()
