"""Repository listing, deletion and pull behaviour."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from repomind.config.settings import Paths
from repomind.reader.repository_reader import RepositoryReader
from repomind.git.repository_manager import RepositoryManager, RepositoryStatus


class FakeStore:
    """Vector store double."""

    def __init__(self, counts=None):
        self.counts = dict(counts or {})
        self.deleted = []
        self.collection = SimpleNamespace(name="repomind")

    def repo_counts(self):
        return dict(self.counts)

    def count_for_repo(self, repo):
        return self.counts.get(repo, 0)

    def delete_repo(self, repo):
        self.deleted.append(repo)
        return self.counts.pop(repo, 0)


class FakeIndexer:
    """Indexer double that records its calls."""

    def __init__(self, store):
        self.vector_store = store
        self.reader = RepositoryReader()
        self.calls = []

    def index(self, repository, replace=False, on_progress=None, on_stage=None):
        self.calls.append((Path(repository).name, replace))
        if on_stage is not None:
            on_stage("Reading files")
        return {"files": 3, "documents": 3, "chunks": 9, "removed": 0}


def manager_with(tmp_path, on_disk=(), counts=None):
    """Manager wired to fakes, with the given repositories on disk."""
    manager = object.__new__(RepositoryManager)
    paths = Paths(tmp_path)
    paths.ensure()
    for name in on_disk:
        (paths.repositories / name).mkdir(parents=True, exist_ok=True)

    store = FakeStore(counts)
    manager.paths = paths
    manager.indexer = FakeIndexer(store)
    return manager


# -- listing reflects the index, not just the folder (bug 5) -------------


def test_cloned_but_unindexed_is_reported(tmp_path):
    manager = manager_with(tmp_path, on_disk=["a", "b"], counts={"a": 12})
    assert manager.list_repositories() == [
        RepositoryStatus(name="a", on_disk=True, chunks=12),
        RepositoryStatus(name="b", on_disk=True, chunks=0),
    ]
    assert manager.list_repositories()[1].indexed is False


def test_indexed_but_missing_from_disk_is_reported(tmp_path):
    manager = manager_with(tmp_path, on_disk=["a"], counts={"a": 1, "ghost": 5})
    ghost = [r for r in manager.list_repositories() if r.name == "ghost"][0]
    assert ghost.on_disk is False
    assert ghost.chunks == 5


def test_empty_when_nothing_exists(tmp_path):
    assert manager_with(tmp_path).list_repositories() == []


# -- info ----------------------------------------------------------------


def test_info_reports_chunks_and_files(tmp_path):
    manager = manager_with(tmp_path, on_disk=["a"], counts={"a": 7})
    (manager.paths.repositories / "a" / "x.py").write_text("print(1)")

    info = manager.info("a")
    assert info["chunks"] == 7
    assert info["files"] == 1
    assert info["indexable_files"] == 1


def test_info_rejects_unknown_repo(tmp_path):
    with pytest.raises(FileNotFoundError):
        manager_with(tmp_path).info("nope")


# -- delete ---------------------------------------------------------------


def test_delete_clears_index_and_disk(tmp_path):
    manager = manager_with(tmp_path, on_disk=["a"], counts={"a": 4})
    result = manager.delete("a")

    assert result["chunks_removed"] == 4
    assert result["files_removed"] is True
    assert not (manager.paths.repositories / "a").exists()


def test_delete_cleans_orphaned_chunks(tmp_path):
    # Indexed but never on disk: the chunks must still go.
    manager = manager_with(tmp_path, counts={"ghost": 3})
    assert manager.delete("ghost")["chunks_removed"] == 3


def test_delete_rejects_unknown_repo(tmp_path):
    with pytest.raises(FileNotFoundError):
        manager_with(tmp_path).delete("nope")


# -- reindex and clone guards (bug 6) --------------------------------------


def test_reindex_replaces_existing_chunks(tmp_path):
    manager = manager_with(tmp_path, on_disk=["a"], counts={"a": 4})
    manager.reindex("a")
    assert manager.indexer.calls == [("a", True)]


def test_reindex_rejects_uncloned_repo(tmp_path):
    with pytest.raises(FileNotFoundError):
        manager_with(tmp_path).reindex("nope")


def test_clone_points_at_pull_when_already_present(tmp_path):
    manager = manager_with(tmp_path, on_disk=["typer"])
    with pytest.raises(FileExistsError, match="pull"):
        manager.clone("https://github.com/fastapi/typer")


def test_repo_name_from_url():
    assert RepositoryManager.get_repo_name("https://github.com/fastapi/typer.git") == "typer"
    assert RepositoryManager.get_repo_name("https://github.com/fastapi/typer/") == "typer"


# -- pull -----------------------------------------------------------------


def test_pull_rejects_uncloned_repo(tmp_path):
    with pytest.raises(FileNotFoundError, match="not cloned"):
        manager_with(tmp_path).pull("nope")


def test_pull_rejects_non_git_directory(tmp_path):
    manager = manager_with(tmp_path, on_disk=["plain"])
    with pytest.raises(RuntimeError, match="not a git repository"):
        manager.pull("plain")
