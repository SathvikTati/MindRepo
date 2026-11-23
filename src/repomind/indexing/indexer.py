"""Indexes a repository into the vector store."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional

from repomind.chunker.text_chunker import TextChunker
from repomind.config.settings import Settings
from repomind.embeddings.embedding_generator import EmbeddingGenerator
from repomind.parser.document_parser import DocumentParser
from repomind.reader.repository_reader import RepositoryReader
from repomind.vectorstore.chroma_store import ChromaStore

ProgressCallback = Callable[[int, int], None]
#: Called with a short label each time indexing enters a new stage.
StageCallback = Callable[[str], None]


class Indexer:
    """Reads, chunks, embeds and stores a repository."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.reader = RepositoryReader()
        self.parser = DocumentParser()
        self.chunker = TextChunker(self.settings)
        self.embedding_generator = EmbeddingGenerator(self.settings)
        self.vector_store = ChromaStore(self.settings)

    def index(
        self,
        repository: Path,
        replace: bool = False,
        on_progress: Optional[ProgressCallback] = None,
        on_stage: Optional[StageCallback] = None,
    ) -> Dict[str, int]:
        """Index a repository; replace=True clears its existing chunks first."""
        repository = repository.resolve()
        if not repository.is_dir():
            raise FileNotFoundError(f"{repository} is not a directory.")

        def stage(label: str) -> None:
            if on_stage is not None:
                on_stage(label)

        removed = 0
        if replace:
            stage("Clearing previous index")
            removed = self.vector_store.delete_repo(repository.name)

        stage("Reading files")
        files = self.reader.read(repository)

        stage(f"Parsing {len(files)} files")
        documents = self.parser.parse_many(files, repository)

        stage("Chunking")
        chunks = self.chunker.chunk_many(documents)

        stage("Embedding")
        embeddings = self.embedding_generator.generate_many(
            [chunk.text for chunk in chunks],
            on_progress=on_progress,
        )

        stage(f"Storing {len(chunks)} chunks")
        stored = self.vector_store.add_many(chunks, embeddings)

        return {
            "files": len(files),
            "documents": len(documents),
            "chunks": stored,
            "removed": removed,
        }
