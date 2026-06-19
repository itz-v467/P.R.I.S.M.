from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    google_api_key: str = ""
    database_url: str = "sqlite+aiosqlite:///./prism_data/prism.db"
    redis_url: str = "redis://localhost:6379"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "prism_memories"
    langsmith_api_key: str = ""
    langsmith_project: str = "prism-dev"
    storage_backend: Literal["memory", "postgres", "qdrant"] = "memory"
    prism_mock_llm: bool = False
    prism_mock_self_heal: bool = False
    worker_interval_hours: float = 24.0
    enable_web_fallback: bool = False
    prism_domain: str = "general"
    prism_confidence_threshold: float = 0.60
    prism_audit_log_enabled: bool = True
    prism_propagation_depth: int = 2
    prism_sdk_api_key: str = ""
    max_heal_cycles: int = 3
    min_trust_threshold: float = 0.30
    min_score_threshold: float = 0.20
    sufficiency_threshold: float = 0.55
    protected_score: float = 0.80
    embedding_model: str = "text-embedding-3-small"
    planner_model: str = "claude-sonnet-4-20250514"
    reasoning_model: str = "claude-sonnet-4-20250514"
    reflection_model: str = "claude-sonnet-4-20250514"
    classifier_model: str = "gpt-4o-mini"
    curator_model: str = "gemini-2.0-flash"
    prism_use_ollama: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_embedding_model: str = "nomic-embed-text"


@lru_cache
def get_settings() -> Settings:
    mock = os.getenv("PRISM_MOCK_LLM", "").lower() in ("1", "true", "yes")
    mock_heal = os.getenv("PRISM_MOCK_SELF_HEAL", "").lower() in ("1", "true", "yes")
    use_ollama = os.getenv("PRISM_USE_OLLAMA", "").lower() in ("1", "true", "yes")
    settings = Settings()
    if mock:
        settings.prism_mock_llm = True
    if mock_heal:
        settings.prism_mock_self_heal = True
    if use_ollama:
        settings.prism_use_ollama = True
    return settings


def reset_settings_cache() -> None:
    get_settings.cache_clear()
