"""Configurable LLM and embedding client wrapper with exponential backoff retries."""

from __future__ import annotations

import json
import random
import time
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when an LLM or embedding call fails after retries."""


def _is_retryable_error(exc: Exception) -> bool:
    """Return True if the exception looks like a transient rate-limit or server error."""
    msg = str(exc).lower()
    retry_signals = (
        "429",
        "rate limit",
        "ratelimit",
        "quota",
        "resource_exhausted",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
        "connection",
        "temporarily unavailable",
        "overloaded",
    )
    return any(sig in msg for sig in retry_signals)


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 6,
    base_delay: float = 2.0,
    max_delay: float = 70.0,
) -> T:
    """Execute `fn` with exponential backoff + jitter on transient errors."""
    import re

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise LLMError(f"LLM call failed: {exc}") from exc
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0, 0.75)
            m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
            if m:
                delay = max(delay, min(75.0, float(m.group(1)) + 2.0))
            time.sleep(delay)
    raise LLMError(f"LLM call failed after {max_retries} retries: {last_exc}")


class LLMClient:
    """Unified interface for structured JSON generation and batch embeddings."""

    def __init__(self, provider: Optional[str] = None) -> None:
        self.provider = (provider or settings.llm_provider).lower()
        if self.provider not in {"gemini", "openai", "ollama"}:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.provider}")

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
    ) -> T:
        """Generate a structured response validated against a Pydantic model."""
        if self.provider == "gemini":
            return retry_with_backoff(
                lambda: self._gemini_structured(prompt, schema, system_prompt, temperature)
            )
        return retry_with_backoff(
            lambda: self._openai_compat_structured(prompt, schema, system_prompt, temperature)
        )

    def embed_texts(self, texts: list[str], batch_size: int = 50) -> list[list[float]]:
        """Generate embedding vectors for a list of strings in batches."""
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            if i > 0:
                time.sleep(1.5)
            batch = texts[i : i + batch_size]
            if self.provider == "gemini":
                vecs = retry_with_backoff(lambda b=batch: self._gemini_embed(b))
            else:
                vecs = retry_with_backoff(lambda b=batch: self._openai_compat_embed(b))
            all_vectors.extend(vecs)
        return all_vectors

    @property
    def embedding_model_name(self) -> str:
        """Return the configured embedding model identifier."""
        if self.provider == "gemini":
            return settings.gemini_embedding_model
        if self.provider == "openai":
            return settings.openai_embedding_model
        return settings.ollama_embedding_model

    # ------------------------------------------------------------------
    # Gemini implementation (google-genai)
    # ------------------------------------------------------------------

    def _get_gemini_client(self):
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set in environment or .env.")
        from google import genai

        return genai.Client(api_key=settings.gemini_api_key)

    def _gemini_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str],
        temperature: float,
    ) -> T:
        from google.genai import types

        client = self._get_gemini_client()
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system_prompt,
        )
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=config,
        )
        raw_text = response.text or ""
        try:
            return schema.model_validate_json(raw_text)
        except ValidationError as exc:
            raise LLMError(f"Gemini output failed Pydantic validation: {exc}") from exc

    def _gemini_embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_gemini_client()
        response = client.models.embed_content(
            model=settings.gemini_embedding_model,
            contents=texts,
        )
        return [list(emb.values) for emb in response.embeddings]

    # ------------------------------------------------------------------
    # OpenAI & Ollama (OpenAI-compatible) implementation
    # ------------------------------------------------------------------

    def _get_openai_client(self):
        from openai import OpenAI

        if self.provider == "openai":
            if not settings.openai_api_key:
                raise LLMError("OPENAI_API_KEY is not set in environment or .env.")
            return OpenAI(api_key=settings.openai_api_key)
        return OpenAI(base_url=settings.ollama_base_url, api_key="ollama")

    def _openai_compat_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str],
        temperature: float,
    ) -> T:
        client = self._get_openai_client()
        model_name = settings.openai_model if self.provider == "openai" else settings.ollama_model
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        sys_msg = (
            f"{system_prompt or 'You are a precise data extraction assistant.'}\n\n"
            f"Respond ONLY with valid JSON matching this JSON Schema:\n{schema_json}"
        )
        response = client.chat.completions.create(
            model=model_name,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        try:
            return schema.model_validate_json(content)
        except ValidationError as exc:
            raise LLMError(f"{self.provider} output failed Pydantic validation: {exc}") from exc

    def _openai_compat_embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_openai_client()
        model_name = (
            settings.openai_embedding_model
            if self.provider == "openai"
            else settings.ollama_embedding_model
        )
        response = client.embeddings.create(model=model_name, input=texts)
        return [list(item.embedding) for item in response.data]

