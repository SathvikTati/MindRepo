"""Model discovery for the settings picker."""

from repomind import providers
from repomind.config.settings import Settings


class FakeModel:
    def __init__(self, name):
        self.model = name


class FakeList:
    def __init__(self, names):
        self.models = [FakeModel(n) for n in names]


def test_local_models_are_listed(monkeypatch):
    class FakeOllama:
        @staticmethod
        def list():
            return FakeList(["qwen2.5-coder:7b", "nomic-embed-text:latest"])

    monkeypatch.setitem(__import__("sys").modules, "ollama", FakeOllama)
    assert providers.ollama_models(Settings()) == [
        "nomic-embed-text:latest",
        "qwen2.5-coder:7b",
    ]


def test_unreachable_ollama_returns_empty(monkeypatch):
    class Broken:
        @staticmethod
        def list():
            raise ConnectionError("down")

    monkeypatch.setitem(__import__("sys").modules, "ollama", Broken)
    # An empty list makes the picker fall back to free text rather than crash.
    assert providers.ollama_models(Settings()) == []


def test_openai_models_are_static():
    assert "gpt-4o-mini" in providers.suggested_models("openai", "llm")
    assert "text-embedding-3-small" in providers.suggested_models("openai", "embedding")


def test_embedding_and_chat_lists_differ():
    chat = providers.suggested_models("openai", "llm")
    embedding = providers.suggested_models("openai", "embedding")
    assert not set(chat) & set(embedding)
