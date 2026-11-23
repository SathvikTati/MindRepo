"""Shared fixtures."""

import pytest

from repomind.config.settings import Settings


@pytest.fixture
def settings():
    """Default settings."""
    return Settings()


@pytest.fixture
def repo(tmp_path):
    """A small fake repository on disk."""
    root = tmp_path / "myrepo"
    (root / "src").mkdir(parents=True)
    (root / "node_modules").mkdir()
    (root / "README.md").write_text("# Title\n\nSome docs.\n")
    (root / "src" / "main.py").write_text("\n".join(f"line {i}" for i in range(1, 51)))
    (root / "src" / "notes.txt").write_text("not indexable")
    (root / "uv.lock").write_text("ignored")
    (root / "node_modules" / "dep.js").write_text("vendored")
    return root


class FakeEmbeddings:
    """Embeddings double that records batch sizes."""

    def __init__(self, fail_times=0, max_batch=None):
        self.batches = []
        self.fail_times = fail_times
        self.max_batch = max_batch
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        self.batches.append(len(texts))
        if self.calls <= self.fail_times:
            raise ConnectionError("provider restarted")
        if self.max_batch is not None and len(texts) > self.max_batch:
            raise RuntimeError("batch too large")
        return [[float(len(t))] for t in texts]

    def embed_query(self, text):
        return [float(len(text))]
