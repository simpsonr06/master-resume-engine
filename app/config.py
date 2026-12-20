"""Application configuration loaded from environment variables / .env."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for LLM providers, paths, and thresholds."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM & Embedding Provider
    llm_provider: Literal["gemini", "openai", "ollama"] = "gemini"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Ollama
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"
    ollama_embedding_model: str = "nomic-embed-text"

    # Directories & Files
    resumes_raw_dir: Path = Path("./resumes_raw")
    data_dir: Path = Path("./data")
    output_dir: Path = Path("./output")
    templates_dir: Path = Path("./templates")
    sqlite_db_path: Path = Path("./data/career_graph.db")
    master_profile_path: Path = Path("./data/master_profile.json")

    # Deduplication & Tailoring
    dedup_similarity_threshold: float = 0.90
    ingest_delay_seconds: float = 1.0


settings = Settings()

