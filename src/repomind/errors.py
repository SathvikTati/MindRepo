"""Turns provider exceptions into one actionable line."""

from __future__ import annotations

import re
from typing import Optional

from repomind.config.settings import Settings


class RepoMindError(Exception):
    """Raised with a message meant to be shown to the user as-is."""


def _ollama_hint(exc: Exception, settings: Settings) -> Optional[str]:
    """Friendly message for an Ollama failure."""
    name = type(exc).__name__
    text = str(exc)
    host = settings.ollama_base_url or "http://localhost:11434"

    if isinstance(exc, ConnectionError) or "Failed to connect to Ollama" in text:
        return (
            f"Ollama is not reachable at {host}.\n"
            "Start it with 'ollama serve', or install it from https://ollama.com"
        )

    if name == "ResponseError":
        status = getattr(exc, "status_code", None)
        missing = re.search(r"model '([^']+)' not found", text)
        if missing or status == 404:
            model = missing.group(1) if missing else "the configured model"
            return (
                f"Ollama does not have the model '{model}'.\n"
                f"Pull it with 'ollama pull {model}', or pick another with "
                "'repomind settings'."
            )
        return f"Ollama rejected the request: {text}"

    return None


def _openai_hint(exc: Exception) -> Optional[str]:
    """Friendly message for an OpenAI failure."""
    name = type(exc).__name__

    if name == "AuthenticationError":
        return (
            "OpenAI rejected your API key.\n"
            "Update it with 'repomind settings' (choose 'OpenAI API key')."
        )
    if name == "RateLimitError":
        return (
            "OpenAI rate limit or quota reached.\n"
            "Check your plan and billing, or switch to Ollama with "
            "'repomind settings'."
        )
    if name == "APIConnectionError":
        return "Could not reach OpenAI. Check your network connection."
    if name == "NotFoundError":
        return (
            "OpenAI does not offer that model to your account.\n"
            "Pick another with 'repomind settings'."
        )
    if name == "PermissionDeniedError":
        return "Your OpenAI account is not allowed to use that model."

    return None


def friendly_message(exc: Exception, settings: Optional[Settings] = None) -> Optional[str]:
    """Return a user-facing message for a known failure, else None."""
    if isinstance(exc, RepoMindError):
        return str(exc)

    settings = settings or Settings()
    text = str(exc)

    if "dimension" in text.lower() and "expecting" in text.lower():
        return (
            "This repository was indexed with a different embedding model.\n"
            "Re-index it with 'repomind reindex <repo>'."
        )

    module = type(exc).__module__.split(".")[0]

    if module in ("ollama", "httpx") or isinstance(exc, ConnectionError):
        hint = _ollama_hint(exc, settings)
        if hint:
            return hint

    if module == "openai":
        hint = _openai_hint(exc)
        if hint:
            return hint

    # Providers are reached through LangChain, which may re-raise as-is.
    for hint in (_ollama_hint(exc, settings), _openai_hint(exc)):
        if hint:
            return hint

    return None
