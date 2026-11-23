"""Chat model access, provider-agnostic via LangChain."""

from __future__ import annotations

import time
from typing import Callable, Iterator, Optional

from pydantic import BaseModel

from repomind.config.settings import Settings, require_api_key


class LLMResponse(BaseModel):
    """Normalised answer so tracing is identical across providers."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Prompt plus completion tokens."""
        return self.prompt_tokens + self.completion_tokens


def build_chat_model(settings: Optional[Settings] = None):
    """Return a LangChain chat model for the configured provider."""
    settings = settings or Settings()

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": settings.ollama_llm_model,
            "temperature": settings.temperature,
        }
        if settings.ollama_base_url:
            kwargs["base_url"] = settings.ollama_base_url
        return ChatOllama(**kwargs)

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": settings.openai_llm_model,
            "temperature": settings.temperature,
            "api_key": require_api_key("openai"),
            "stream_usage": True,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return ChatOpenAI(**kwargs)

    raise RuntimeError(f"Unsupported LLM provider: {settings.llm_provider!r}")


class LLMClient:
    """Sends a prompt to the configured chat model."""

    def __init__(self, settings: Optional[Settings] = None, model=None) -> None:
        self.settings = settings or Settings()
        self._model = model if model is not None else build_chat_model(self.settings)

    def ask(self, prompt: str) -> LLMResponse:
        """Send a prompt and return a normalised response."""
        started = time.perf_counter()
        message = self._model.invoke(prompt)
        return self._response(message, started, message.content)

    def stream(self, prompt: str, on_token: Callable[[str], None]) -> LLMResponse:
        """Stream a prompt, calling on_token for each piece as it arrives."""
        started = time.perf_counter()
        pieces = []
        last = None

        for chunk in self._model.stream(prompt):
            text = chunk.content or ""
            if text:
                pieces.append(text)
                on_token(text)
            last = chunk if last is None else last + chunk

        return self._response(last, started, "".join(pieces))

    def _response(self, message, started: float, text: str) -> LLMResponse:
        """Normalise a message or accumulated chunk into an LLMResponse."""
        usage = getattr(message, "usage_metadata", None) or {}
        metadata = getattr(message, "response_metadata", None) or {}

        return LLMResponse(
            text=text,
            model=metadata.get("model")
            or metadata.get("model_name")
            or self.settings.llm_model,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            duration_ms=(time.perf_counter() - started) * 1000,
        )
