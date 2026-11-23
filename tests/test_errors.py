"""Provider failures become one actionable line."""

import pytest

from repomind.config.settings import Settings
from repomind.errors import RepoMindError, friendly_message


class FakeOllamaError(Exception):
    """Stands in for ollama.ResponseError."""

    __module__ = "ollama"

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


FakeOllamaError.__name__ = "ResponseError"


def _openai_error(name):
    error = type(name, (Exception,), {"__module__": "openai"})("boom")
    return error


def test_ollama_not_running():
    message = friendly_message(ConnectionError("Failed to connect to Ollama."), Settings())
    assert "not reachable" in message
    assert "ollama serve" in message


def test_ollama_honours_configured_host():
    settings = Settings(ollama_base_url="http://box:1234")
    message = friendly_message(ConnectionError("Failed to connect to Ollama."), settings)
    assert "http://box:1234" in message


def test_ollama_model_missing_names_the_pull_command():
    message = friendly_message(FakeOllamaError("model 'llama3' not found", 404), Settings())
    assert "ollama pull llama3" in message


def test_openai_bad_key():
    message = friendly_message(_openai_error("AuthenticationError"), Settings())
    assert "rejected your API key" in message


def test_openai_rate_limit():
    message = friendly_message(_openai_error("RateLimitError"), Settings())
    assert "rate limit" in message.lower()


def test_openai_unreachable():
    message = friendly_message(_openai_error("APIConnectionError"), Settings())
    assert "Could not reach OpenAI" in message


def test_openai_model_not_available():
    message = friendly_message(_openai_error("NotFoundError"), Settings())
    assert "does not offer that model" in message


def test_embedding_dimension_mismatch_suggests_reindex():
    exc = Exception("Collection expecting embedding with dimension of 768, got 1536")
    assert "reindex" in friendly_message(exc, Settings())


def test_repomind_error_passes_through():
    assert friendly_message(RepoMindError("say this"), Settings()) == "say this"


def test_unknown_error_is_not_swallowed():
    # Anything unrecognised must keep its traceback rather than be guessed at.
    assert friendly_message(ValueError("something odd"), Settings()) is None
