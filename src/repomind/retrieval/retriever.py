"""Semantic search over an indexed repository."""

from __future__ import annotations

from typing import List, Optional

from repomind.config.settings import Settings
from repomind.embeddings.embedding_generator import EmbeddingGenerator
from repomind.models.retrieved_chunk import RetrievedChunk
from repomind.vectorstore.chroma_store import ChromaStore


class Retriever:
    """Embeds a question and returns the closest chunks from one repository."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.embedding_generator = EmbeddingGenerator(self.settings)
        self.vector_store = ChromaStore(self.settings)

    def retrieve(
        self,
        repo: str,
        question: str,
        k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Return the k closest chunks to the question."""
        embedding = self.embedding_generator.generate(question)

        results = self.vector_store.search(
            repo=repo,
            embedding=embedding,
            k=k or self.settings.retrieval_k,
        )

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]

        return [
            RetrievedChunk(
                repo=metadata["repo"],
                text=document,
                path=metadata["path"],
                start_line=metadata["start_line"],
                end_line=metadata["end_line"],
            )
            for document, metadata in zip(documents, metadatas)
        ]
