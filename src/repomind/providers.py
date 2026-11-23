"""Discovery of models available from a provider."""

from __future__ import annotations

from typing import List, Optional

from repomind.config.settings import Settings

OPENAI_LLM_MODELS = ("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1")
OPENAI_EMBEDDING_MODELS = ("text-embedding-3-small", "text-embedding-3-large")


def ollama_models(settings: Optional[Settings] = None) -> List[str]:
    """Models pulled locally, or an empty list when Ollama is unreachable."""
    settings = settings or Settings()
    try:
        import ollama

        client = (
            ollama.Client(host=settings.ollama_base_url)
            if settings.ollama_base_url
            else ollama
        )
        return sorted(model.model for model in client.list().models if model.model)
    except Exception:
        return []


def suggested_models(provider: str, kind: str, settings: Optional[Settings] = None):
    """Model names to offer for a provider, for 'llm' or 'embedding'."""
    if provider == "ollama":
        return ollama_models(settings)
    if kind == "embedding":
        return list(OPENAI_EMBEDDING_MODELS)
    return list(OPENAI_LLM_MODELS)
