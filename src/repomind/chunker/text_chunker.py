"""Splits documents into overlapping line windows."""

from __future__ import annotations

from typing import List, Optional, Sequence

from repomind.config.settings import Settings
from repomind.models.chunk import Chunk
from repomind.models.document import Document


class TextChunker:
    """Line-window chunker sized from settings."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None,
    ) -> None:
        settings = settings or Settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.overlap = settings.chunk_overlap if overlap is None else overlap

        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be smaller than chunk_size ({self.chunk_size})"
            )

    def chunk(self, document: Document) -> List[Chunk]:
        """Split one document into chunks, skipping blank windows."""
        lines = document.content.splitlines()
        step = self.chunk_size - self.overlap
        chunks = []

        for start in range(0, len(lines), step):
            window = lines[start : start + self.chunk_size]
            if not window or not any(line.strip() for line in window):
                continue

            chunks.append(
                Chunk(
                    repo=document.metadata["repo"],
                    text="\n".join(window),
                    path=document.path,
                    start_line=start + 1,
                    end_line=start + len(window),
                )
            )

        return chunks

    def chunk_many(self, documents: Sequence[Document]) -> List[Chunk]:
        """Split many documents."""
        chunks: List[Chunk] = []
        for document in documents:
            chunks.extend(self.chunk(document))
        return chunks
