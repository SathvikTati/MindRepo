"""Batched embedding generation with retry and batch splitting."""

from __future__ import annotations

import logging
import time
from typing import Callable, Iterable, List, Optional, Sequence

from repomind.config.settings import Settings
from repomind.embeddings.factory import build_embeddings

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]

MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 2.0


class EmbeddingGenerator:
    """Turns text into vectors using the configured provider."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embeddings=None,
        batch_size: Optional[int] = None,
    ) -> None:
        self.settings = settings or Settings()
        self._embeddings = (
            embeddings if embeddings is not None else build_embeddings(self.settings)
        )
        self.batch_size = batch_size or self.settings.embed_batch_size

    @property
    def model(self) -> str:
        """Active embedding model name."""
        return self.settings.embedding_model

    def generate(self, text: str) -> List[float]:
        """Embed a single query string."""
        return self._embeddings.embed_query(text)

    def generate_many(
        self,
        texts: Sequence[str],
        on_progress: Optional[ProgressCallback] = None,
    ) -> List[List[float]]:
        """Embed many texts in batches, reporting progress."""
        texts = list(texts)
        total = len(texts)
        if total == 0:
            return []

        vectors: List[List[float]] = []
        for batch in _batched(texts, self.batch_size):
            vectors.extend(self._embed_batch(list(batch), offset=len(vectors)))
            if on_progress is not None:
                on_progress(len(vectors), total)

        return vectors

    def _embed_batch(self, batch: List[str], offset: int) -> List[List[float]]:
        """Embed one batch, retrying then splitting before giving up."""
        last_error: Optional[Exception] = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                vectors = self._embeddings.embed_documents(batch)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Embedding batch of %d failed (attempt %d/%d): %s",
                    len(batch), attempt, MAX_ATTEMPTS, exc,
                )
                if attempt < MAX_ATTEMPTS:
                    time.sleep(RETRY_DELAY_SECONDS * attempt)
                continue

            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Embedding provider '{self.settings.embedding_provider}' "
                    f"returned {len(vectors)} vectors for {len(batch)} texts "
                    f"(model={self.model})."
                )
            return vectors

        if len(batch) > 1:
            middle = len(batch) // 2
            logger.warning("Splitting failed batch of %d into two halves.", len(batch))
            return [
                *self._embed_batch(batch[:middle], offset),
                *self._embed_batch(batch[middle:], offset + middle),
            ]

        raise RuntimeError(
            f"Failed to embed text at position {offset} "
            f"({len(batch[0])} characters) with "
            f"{self.settings.embedding_provider}/{self.model} "
            f"after {MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error


def _batched(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    """Yield fixed-size slices."""
    for start in range(0, len(items), size):
        yield items[start : start + size]
