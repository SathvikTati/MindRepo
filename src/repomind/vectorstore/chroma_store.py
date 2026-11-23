"""ChromaDB persistence for chunk embeddings."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Optional, Sequence

import chromadb

from repomind.config.settings import Settings, paths_for
from repomind.models.chunk import Chunk


class ChromaStore:
    """Stores and searches chunk embeddings in a per-model collection."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        database_dir = paths_for(self.settings).ensure().database

        self.client = chromadb.PersistentClient(path=str(database_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.settings.collection_name
        )

    @staticmethod
    def chunk_id(chunk: Chunk) -> str:
        """Stable id; includes the repo so relative paths cannot collide."""
        return f"{chunk.repo}:{chunk.path}:{chunk.start_line}"

    @staticmethod
    def _metadata(chunk: Chunk) -> Dict[str, object]:
        """Metadata stored alongside a chunk."""
        return {
            "repo": chunk.repo,
            "path": str(chunk.path),
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
        }

    def add_many(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Upsert chunks so re-indexing replaces rather than duplicates."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[self.chunk_id(chunk) for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=list(embeddings),
            metadatas=[self._metadata(chunk) for chunk in chunks],
        )
        return len(chunks)

    def search(self, repo: str, embedding: Sequence[float], k: int = 5):
        """Nearest chunks within one repository."""
        return self.collection.query(
            query_embeddings=[list(embedding)],
            n_results=k,
            where={"repo": repo},
        )

    def delete_repo(self, repo: str) -> int:
        """Remove every chunk belonging to a repository."""
        removed = self.count_for_repo(repo)
        if removed:
            self.collection.delete(where={"repo": repo})
        return removed

    def count_for_repo(self, repo: str) -> int:
        """Number of indexed chunks for a repository."""
        result = self.collection.get(where={"repo": repo}, include=[])
        return len(result.get("ids", []))

    def repo_counts(self) -> Dict[str, int]:
        """Chunk count per indexed repository."""
        result = self.collection.get(include=["metadatas"])
        counts = Counter(
            metadata.get("repo")
            for metadata in result.get("metadatas") or []
            if metadata and metadata.get("repo")
        )
        return dict(sorted(counts.items()))
