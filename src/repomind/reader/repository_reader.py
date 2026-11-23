"""Finds indexable files inside a repository."""

from __future__ import annotations

from pathlib import Path
from typing import List

from repomind.languages import IGNORED_DIRECTORIES, IGNORED_FILENAMES, is_supported


class RepositoryReader:
    """Walks a repository and returns indexable file paths."""

    def __init__(self) -> None:
        self.ignored_dirs = IGNORED_DIRECTORIES
        self.ignored_files = IGNORED_FILENAMES

    def read(self, repository_path: Path) -> List[Path]:
        """Return every indexable file under the repository."""
        files = []

        for file in sorted(repository_path.rglob("*")):
            if any(part in self.ignored_dirs for part in file.parts):
                continue
            if file.name in self.ignored_files:
                continue
            if file.is_file() and is_supported(file):
                files.append(file)

        return files
