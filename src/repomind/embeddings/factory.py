"""Builds the active embedding model from settings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from repomind.config.settings import Settings, require_api_key

if TYPE_CHECKING:  # pragma: no cover
    from langchain_core.embeddings import Embeddings


def build_embeddings(settings: Optional[Settings] = None) -> "Embeddings":
    """Return a LangChain embeddings client for the configured provider."""
    settings = settings or Settings()
    provider = settings.embedding_provider

    if provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-ollama is not installed. Run 'pip install langchain-ollama'."
            ) from exc

        kwargs = {"model": settings.ollama_embedding_model}
        if settings.ollama_base_url:
            kwargs["base_url"] = settings.ollama_base_url
        return OllamaEmbeddings(**kwargs)

    if provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-openai is not installed. Run 'pip install langchain-openai'."
            ) from exc

        kwargs = {
            "model": settings.openai_embedding_model,
            "api_key": require_api_key("openai"),
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return OpenAIEmbeddings(**kwargs)

    raise RuntimeError(f"Unsupported embedding provider: {provider!r}")
