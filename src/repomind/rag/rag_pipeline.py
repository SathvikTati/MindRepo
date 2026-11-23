"""Retrieval-augmented question answering."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from repomind.config.settings import Settings
from repomind.llm.client import LLMClient
from repomind.models.retrieved_chunk import RetrievedChunk
from repomind.observability.phoenix import get_tracer
from repomind.prompt.prompt_builder import History, PromptBuilder
from repomind.retrieval.retriever import Retriever


class RAGPipeline:
    """Retrieve relevant chunks, build a prompt, ask the model."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.retriever = Retriever(self.settings)
        self.prompt_builder = PromptBuilder()
        self.llm = LLMClient(self.settings)
        self.tracer = get_tracer(self.settings)

    def prepare(
        self,
        repo: str,
        question: str,
        history: Optional[History] = None,
    ) -> Tuple[List[RetrievedChunk], str]:
        """Retrieve context and build the prompt, before any generation."""
        with self.tracer.start_as_current_span("Retrieve") as span:
            chunks = self.retriever.retrieve(repo, question)

            span.set_attribute("repo", repo)
            span.set_attribute("question", question)
            span.set_attribute("embedding_provider", self.settings.embedding_provider)
            span.set_attribute("embedding_model", self.settings.embedding_model)
            span.set_attribute("chunks_retrieved", len(chunks))
            span.set_attribute("retrieved_files", [str(c.path) for c in chunks])

        with self.tracer.start_as_current_span("Build Prompt") as span:
            prompt = self.prompt_builder.build(question, chunks, history)
            span.set_attribute("prompt_length", len(prompt))

        return chunks, prompt

    def generate(
        self,
        prompt: str,
        on_token: Optional[Callable[[str], None]] = None,
    ):
        """Run the model, streaming when on_token is given."""
        with self.tracer.start_as_current_span("LLM") as span:
            response = (
                self.llm.stream(prompt, on_token)
                if on_token is not None
                else self.llm.ask(prompt)
            )

            span.set_attribute("llm_provider", self.settings.llm_provider)
            span.set_attribute("model", response.model)
            span.set_attribute("prompt_tokens", response.prompt_tokens)
            span.set_attribute("completion_tokens", response.completion_tokens)
            span.set_attribute("total_tokens", response.total_tokens)
            span.set_attribute("duration_ms", response.duration_ms)
            span.set_attribute("streamed", on_token is not None)

        return response

    def ask(
        self,
        repo: str,
        question: str,
        history: Optional[History] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Answer a question about a repository, with sources."""
        with self.tracer.start_as_current_span("RAG Pipeline"):
            chunks, prompt = self.prepare(repo, question, history)
            response = self.generate(prompt, on_token)

        return {
            "answer": response.text,
            "sources": chunks,
            "model": response.model,
            "provider": self.settings.llm_provider,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
