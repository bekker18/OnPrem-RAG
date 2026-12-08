"""Application settings, read from environment variables and an optional .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden by an environment
    variable with the same name in upper case, e.g. OLLAMA_BASE_URL."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://ollama:11434"
    qdrant_url: str = "http://qdrant:6333"
    health_timeout_s: float = 2.0


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them on every call."""
    return Settings()
