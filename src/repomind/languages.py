"""File types RepoMind indexes. Single source of truth for reader and parser."""

from pathlib import Path
from typing import Dict, FrozenSet

LANGUAGES_BY_EXTENSION: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".md": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
}

DEFAULT_LANGUAGE = "text"

IGNORED_DIRECTORIES: FrozenSet[str] = frozenset(
    {
        ".git", ".hg", ".svn", ".tox", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", "__pycache__", "node_modules", "venv", ".venv",
        "env", "dist", "build", "site-packages", ".idea", ".vscode",
    }
)

IGNORED_FILENAMES: FrozenSet[str] = frozenset(
    {
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
        "Cargo.lock", "composer.lock", "uv.lock", ".DS_Store",
    }
)


def supported_extensions() -> FrozenSet[str]:
    """Extensions the reader collects."""
    return frozenset(LANGUAGES_BY_EXTENSION)


def language_for(path: Path) -> str:
    """Language label for a path."""
    return LANGUAGES_BY_EXTENSION.get(path.suffix.lower(), DEFAULT_LANGUAGE)


def is_supported(path: Path) -> bool:
    """True when RepoMind can index this path."""
    return path.suffix.lower() in LANGUAGES_BY_EXTENSION
