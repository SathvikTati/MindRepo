"""Clone, update, index and inspect repositories."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional

from git import GitCommandError, InvalidGitRepositoryError, RemoteProgress, Repo
from pydantic import BaseModel

from repomind.config.settings import Settings, paths_for
from repomind.indexing.indexer import Indexer, ProgressCallback, StageCallback


class _CloneProgress(RemoteProgress):
    """Forwards git clone progress to a stage callback."""

    def __init__(self, on_stage: Optional[StageCallback]) -> None:
        super().__init__()
        self.on_stage = on_stage

    def update(self, op_code, cur_count, max_count=None, message=""):
        if self.on_stage is None:
            return
        if max_count:
            percent = min(100, int(cur_count / max_count * 100))
            self.on_stage(f"Cloning {percent}%")
        elif message:
            self.on_stage(f"Cloning {message}")


class RepositoryStatus(BaseModel):
    """On-disk presence and index state, reported separately."""

    name: str
    on_disk: bool
    chunks: int

    @property
    def indexed(self) -> bool:
        """True when the repository has chunks in the index."""
        return self.chunks > 0


class RepositoryManager:
    """Owns the repositories directory and keeps the index in step with it."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.paths = paths_for(self.settings).ensure()
        self.indexer = Indexer(self.settings)

    @property
    def vector_store(self):
        """The underlying vector store."""
        return self.indexer.vector_store

    @staticmethod
    def get_repo_name(url: str) -> str:
        """Repository name from a clone URL."""
        return url.rstrip("/").split("/")[-1].replace(".git", "")

    def path_for(self, repo: str) -> Path:
        """Where a repository lives on disk."""
        return self.paths.repository(repo)

    def _require_path(self, repo: str) -> Path:
        """Return a cloned repository's path or raise."""
        path = self.path_for(repo)
        if not path.exists():
            raise FileNotFoundError(f"Repository '{repo}' is not cloned at {path}.")
        return path

    def clone(
        self,
        url: str,
        on_progress: Optional[ProgressCallback] = None,
        on_stage: Optional[StageCallback] = None,
    ) -> Dict[str, object]:
        """Clone a repository and index it."""
        repo_name = self.get_repo_name(url)
        destination = self.path_for(repo_name)

        if destination.exists():
            raise FileExistsError(
                f"Repository '{repo_name}' already exists at {destination}. "
                f"Use 'repomind pull {repo_name}' to update it, or "
                f"'repomind reindex {repo_name}' to rebuild its index."
            )

        if on_stage is not None:
            on_stage("Cloning")

        try:
            Repo.clone_from(url, destination, progress=_CloneProgress(on_stage))
        except GitCommandError as exc:
            if destination.exists():
                shutil.rmtree(destination, ignore_errors=True)
            raise RuntimeError(
                f"Failed to clone {url}: {exc.stderr.strip() if exc.stderr else exc}"
            ) from exc

        stats = self.indexer.index(
            destination, replace=True, on_progress=on_progress, on_stage=on_stage
        )
        return {"repo": repo_name, "path": destination, **stats}

    def pull(
        self,
        repo: str,
        reindex: bool = True,
        on_progress: Optional[ProgressCallback] = None,
        on_stage: Optional[StageCallback] = None,
    ) -> Dict[str, object]:
        """Fetch the latest commits and refresh the index if anything moved."""
        path = self._require_path(repo)

        try:
            git_repo = Repo(path)
        except InvalidGitRepositoryError as exc:
            raise RuntimeError(
                f"'{repo}' is not a git repository, so it cannot be pulled."
            ) from exc

        if git_repo.bare:
            raise RuntimeError(f"'{repo}' is a bare repository.")
        if not git_repo.remotes:
            raise RuntimeError(f"'{repo}' has no remote to pull from.")

        before = git_repo.head.commit.hexsha
        branch = git_repo.active_branch.name if not git_repo.head.is_detached else None

        if on_stage is not None:
            on_stage("Pulling")

        try:
            git_repo.remotes.origin.pull(progress=_CloneProgress(on_stage))
        except GitCommandError as exc:
            raise RuntimeError(
                f"Failed to pull '{repo}': {exc.stderr.strip() if exc.stderr else exc}"
            ) from exc

        after = git_repo.head.commit.hexsha
        changed = before != after
        commits = len(list(git_repo.iter_commits(f"{before}..{after}"))) if changed else 0

        result: Dict[str, object] = {
            "repo": repo,
            "branch": branch,
            "before": before[:8],
            "after": after[:8],
            "changed": changed,
            "commits": commits,
            "reindexed": False,
        }

        if changed and reindex:
            result.update(
                self.indexer.index(
                    path, replace=True, on_progress=on_progress, on_stage=on_stage
                )
            )
            result["reindexed"] = True

        return result

    def reindex(
        self,
        repo: str,
        on_progress: Optional[ProgressCallback] = None,
        on_stage: Optional[StageCallback] = None,
    ) -> Dict[str, object]:
        """Rebuild a repository's index from what is on disk."""
        path = self._require_path(repo)
        stats = self.indexer.index(
            path, replace=True, on_progress=on_progress, on_stage=on_stage
        )
        return {"repo": repo, **stats}

    def delete(self, repo: str) -> Dict[str, object]:
        """Remove a repository from the index first, then from disk."""
        removed_chunks = self.vector_store.delete_repo(repo)

        path = self.path_for(repo)
        existed = path.exists()
        if existed:
            shutil.rmtree(path)

        if not existed and not removed_chunks:
            raise FileNotFoundError(
                f"Repository '{repo}' not found on disk or in the index."
            )

        return {"repo": repo, "chunks_removed": removed_chunks, "files_removed": existed}

    def list_repositories(self) -> List[RepositoryStatus]:
        """Every repository known either on disk or in the index."""
        indexed = self.vector_store.repo_counts()

        on_disk = set()
        if self.paths.repositories.exists():
            on_disk = {p.name for p in self.paths.repositories.iterdir() if p.is_dir()}

        return [
            RepositoryStatus(
                name=name,
                on_disk=name in on_disk,
                chunks=indexed.get(name, 0),
            )
            for name in sorted(on_disk | set(indexed))
        ]

    def info(self, repo: str) -> Dict[str, object]:
        """Details about one repository."""
        path = self.path_for(repo)
        chunks = self.vector_store.count_for_repo(repo)

        if not path.exists() and not chunks:
            raise FileNotFoundError(
                f"Repository '{repo}' not found on disk or in the index."
            )

        info: Dict[str, object] = {
            "name": repo,
            "path": str(path) if path.exists() else "not cloned",
            "files": 0,
            "indexable_files": 0,
            "chunks": chunks,
            "collection": self.vector_store.collection.name,
            "branch": "-",
            "commit": "-",
        }

        if path.exists():
            info["files"] = sum(1 for f in path.rglob("*") if f.is_file())
            info["indexable_files"] = len(self.indexer.reader.read(path))
            try:
                git_repo = Repo(path)
                info["commit"] = git_repo.head.commit.hexsha[:8]
                info["branch"] = (
                    "detached"
                    if git_repo.head.is_detached
                    else git_repo.active_branch.name
                )
            except (InvalidGitRepositoryError, ValueError):
                pass

        return info
