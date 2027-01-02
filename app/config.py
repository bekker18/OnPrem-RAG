"""Application settings.

Sources, highest priority first: environment variables, the .env file,
config/settings.yaml, then the defaults below.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# Anchored to this file, so it is found from any working directory.
# A missing YAML file is not an error in pydantic-settings: it silently falls back to the defaults.
CONFIG_FILE = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


class DocumentOverride(BaseModel):
    """Per-file ingestion settings, keyed by filename under `ingest.documents`."""

    model_config = ConfigDict(extra="forbid")

    pages: tuple[int, int] | None = None  # inclusive 1-based PDF pages; None = all
    page_label_offset: int = 0  # for PDFs without labels: printed = PDF page + offset

    @model_validator(mode="after")
    def check_pages(self) -> Self:
        first, last = self.pages or (1, 1)
        if not 1 <= first <= last:
            raise ValueError(f"need 1 <= first <= last, got pages={self.pages}")
        if first + self.page_label_offset < 1:
            raise ValueError(f"offset {self.page_label_offset} gives a label below 1")
        return self


class IngestSettings(BaseModel):
    """The `ingest:` section of settigns.yaml."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path = Path("data/raw")
    min_page_chars: int = Field(default=200, ge=0)
    tokenizer_file: Path = Path("config/nomic-embed-text-tokenizer.json")
    chunk_tokens: int = Field(default=500, gt=0)
    chunk_overlap_tokens: int = Field(default=75, ge=0)
    toc_exclude: list[re.Pattern[str]] = []
    documents: dict[str, DocumentOverride] = {}

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_tokens")
        return self


class EmbeddingSettings(BaseModel):
    """The `embedding:` section of settings.yaml."""

    model_config = ConfigDict(extra="forbid")

    model: str = "nomic-embed-text"
    dimensions: int = Field(default=768, gt=0)
    batch_size: int = Field(default=32, gt=0)
    timeout_s: float = Field(default=60.0, gt=0)
    document_prefix: str = "search_document: "
    query_prefix: str = "search_query: "


class RetrievalSettings(BaseModel):
    """The `retrieval:` section of settings.yaml."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=5, gt=0)


class Settings(BaseSettings):
    """Runtime configuration. Every top-level field can be overridden by an environment
    variable with the same name in upper case, e.g. OLLAMA_BASE_URL."""

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", yaml_file=CONFIG_FILE
    )

    ollama_base_url: str = "http://ollama:11434"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "documents"
    health_timeout_s: float = 2.0
    ingest: IngestSettings = IngestSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Add settings.yaml as the lowest-priority source."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            YamlConfigSettingsSource(settings_cls),
        )


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them on every call."""
    return Settings()
