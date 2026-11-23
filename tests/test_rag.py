"""Prompt building, streaming and the retrieve/generate split."""

from pathlib import Path

import pytest

from repomind.config.settings import Settings
from repomind.llm.client import LLMClient, LLMResponse
from repomind.prompt.prompt_builder import MAX_HISTORY_TURNS, PromptBuilder


class Chunk:
    def __init__(self, path="a.py", start=1, end=5, text="code"):
        self.path = Path(path)
        self.start_line = start
        self.end_line = end
        self.text = text
        self.repo = "r"


class ChunkMessage:
    """Minimal stand-in for a LangChain message chunk."""

    def __init__(self, content, usage=None, metadata=None):
        self.content = content
        self.usage_metadata = usage or {}
        self.response_metadata = metadata or {}

    def __add__(self, other):
        return ChunkMessage(
            self.content + other.content,
            other.usage_metadata or self.usage_metadata,
            other.response_metadata or self.response_metadata,
        )


class StreamingModel:
    def __init__(self, pieces):
        self.pieces = pieces

    def invoke(self, prompt):
        return ChunkMessage(
            "".join(self.pieces),
            {"input_tokens": 7, "output_tokens": 3},
            {"model": "fake"},
        )

    def stream(self, prompt):
        for index, piece in enumerate(self.pieces):
            last = index == len(self.pieces) - 1
            yield ChunkMessage(
                piece,
                {"input_tokens": 7, "output_tokens": 3} if last else {},
                {"model": "fake"} if last else {},
            )


# -- prompt ---------------------------------------------------------------


def test_context_cites_file_and_lines():
    prompt = PromptBuilder().build("q", [Chunk("src/x.py", 10, 20)])
    assert "src/x.py:10-20" in prompt
    assert "q" in prompt


def test_history_is_included():
    prompt = PromptBuilder().build("now", [Chunk()], history=[("before", "answer")])
    assert "Earlier in this conversation" in prompt
    assert "before" in prompt and "answer" in prompt


def test_history_is_capped():
    history = [(f"q{i}", f"a{i}") for i in range(20)]
    prompt = PromptBuilder().build("now", [Chunk()], history=history)
    assert "q19" in prompt
    assert f"q{19 - MAX_HISTORY_TURNS}" not in prompt


def test_no_history_section_when_empty():
    assert "Earlier in this conversation" not in PromptBuilder().build("q", [Chunk()])


# -- streaming (item 4) ----------------------------------------------------


def test_stream_emits_each_piece():
    seen = []
    client = LLMClient(Settings(), model=StreamingModel(["Hel", "lo ", "world"]))
    response = client.stream("prompt", seen.append)

    assert seen == ["Hel", "lo ", "world"]
    assert response.text == "Hello world"


def test_stream_reports_usage():
    client = LLMClient(Settings(), model=StreamingModel(["a", "b"]))
    response = client.stream("prompt", lambda _: None)

    assert response.prompt_tokens == 7
    assert response.completion_tokens == 3
    assert response.total_tokens == 10


def test_stream_and_invoke_agree():
    model = StreamingModel(["one ", "two"])
    client = LLMClient(Settings(), model=model)
    assert client.stream("p", lambda _: None).text == client.ask("p").text


def test_empty_pieces_are_not_emitted():
    seen = []
    client = LLMClient(Settings(), model=StreamingModel(["a", "", "b"]))
    client.stream("p", seen.append)
    assert seen == ["a", "b"]


# -- pipeline split --------------------------------------------------------


def _pipeline(model, chunks):
    from repomind.rag import rag_pipeline as module

    pipeline = module.RAGPipeline.__new__(module.RAGPipeline)
    pipeline.settings = Settings()
    pipeline.prompt_builder = PromptBuilder()
    pipeline.llm = LLMClient(pipeline.settings, model=model)
    pipeline.tracer = module.get_tracer(pipeline.settings)

    class Retriever:
        def retrieve(self, repo, question):
            return chunks

    pipeline.retriever = Retriever()
    return pipeline


def test_prepare_returns_sources_before_generating():
    # The CLI needs sources up front so it can show context while streaming.
    pipeline = _pipeline(StreamingModel(["x"]), [Chunk()])
    chunks, prompt = pipeline.prepare("repo", "question")

    assert len(chunks) == 1
    assert "question" in prompt


def test_ask_streams_when_given_a_callback():
    seen = []
    pipeline = _pipeline(StreamingModel(["a", "b"]), [Chunk()])
    result = pipeline.ask("repo", "q", on_token=seen.append)

    assert seen == ["a", "b"]
    assert result["answer"] == "ab"
    assert result["sources"]


def test_ask_without_callback_does_not_stream():
    pipeline = _pipeline(StreamingModel(["a", "b"]), [Chunk()])
    assert pipeline.ask("repo", "q")["answer"] == "ab"


def test_no_chunks_is_reported_not_hidden():
    pipeline = _pipeline(StreamingModel(["x"]), [])
    chunks, _ = pipeline.prepare("repo", "q")
    assert chunks == []
