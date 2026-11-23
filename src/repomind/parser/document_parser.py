"""Reads files into Document objects."""

from __future__ import annotations

from pathlib import Path
from typing import List

from repomind.languages import language_for
from repomind.models.document import Document


class DocumentParser:
    """Turns file paths into documents tagged with their repository."""

    def parse(self, path: Path, repository_root: Path) -> Document:
        """Parse one file; repo name and stored path derive from the root."""
        root = repository_root.resolve()
        resolved = path.resolve()

        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"{path} is not inside repository {repository_root}") from exc

        return Document(
            path=relative,
            language=language_for(resolved),
            content=resolved.read_text(encoding="utf-8", errors="ignore"),
            metadata={
                "repo": root.name,
                "extension": resolved.suffix,
                "filename": resolved.name,
                "size": resolved.stat().st_size,
            },
        )

    def parse_many(self, files: List[Path], repository_root: Path) -> List[Document]:
        """Parse many files from the same repository."""
        return [self.parse(file, repository_root) for file in files]
