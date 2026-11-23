"""CLI helpers: source grouping, repo resolution, version."""

import pytest
import typer

from repomind.cli import app as cli
from repomind.errors import RepoMindError


class Status:
    def __init__(self, name, chunks=0, on_disk=True):
        self.name = name
        self.chunks = chunks
        self.on_disk = on_disk

    @property
    def indexed(self):
        return self.chunks > 0


class FakeManager:
    def __init__(self, repositories):
        self._repositories = repositories

    def list_repositories(self):
        return list(self._repositories)


class Chunk:
    def __init__(self, path, start, end):
        self.path = path
        self.start_line = start
        self.end_line = end
        self.text = "code"


# -- line range merging (item 6) -----------------------------------------


def test_touching_ranges_merge():
    assert cli._merge_ranges([(61, 90), (81, 110)]) == [(61, 110)]


def test_adjacent_ranges_merge():
    assert cli._merge_ranges([(1, 10), (11, 20)]) == [(1, 20)]


def test_distant_ranges_stay_separate():
    assert cli._merge_ranges([(1, 10), (50, 60)]) == [(1, 10), (50, 60)]


def test_ranges_are_sorted():
    assert cli._merge_ranges([(50, 60), (1, 10)]) == [(1, 10), (50, 60)]


def test_sources_group_by_file(capsys):
    # Three chunks over two files collapse to two rows with merged ranges.
    sources = [
        Chunk("a.py", 1, 10),
        Chunk("a.py", 11, 20),
        Chunk("b.py", 5, 6),
    ]
    cli._print_sources(sources)
    out = capsys.readouterr().out

    assert out.count("a.py") == 1
    assert "1-20" in out
    assert "5-6" in out


# -- row padding ---------------------------------------------------------


def test_long_label_keeps_a_gap():
    row = cli._row("Port5_TheFinalTempest", "140 chunks", 18)
    assert "Tempest  140" in row


def test_short_label_is_padded():
    assert cli._row("typer", "x", 10) == "typer     x"


# -- repo resolution (item 3) --------------------------------------------


def test_named_repo_is_returned_as_is():
    manager = FakeManager([Status("a", 1), Status("b", 2)])
    assert cli._resolve_repo(manager, "b") == "b"


def test_single_repo_needs_no_prompt():
    manager = FakeManager([Status("only", 5)])
    assert cli._resolve_repo(manager, None) == "only"


def test_no_repos_explains_how_to_add_one():
    with pytest.raises(RepoMindError, match="clone"):
        cli._resolve_repo(FakeManager([]), None)


def test_indexed_only_ignores_unindexed():
    manager = FakeManager([Status("indexed", 7), Status("empty", 0)])
    assert cli._resolve_repo(manager, None, indexed_only=True) == "indexed"


def test_picker_offers_every_repo(monkeypatch):
    manager = FakeManager([Status("a", 1), Status("b", 2)])
    captured = {}

    def select(message, choices, **kwargs):
        captured["values"] = [c.value for c in choices]

        class P:
            def ask(self):
                return "b"

        return P()

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.questionary, "select", select)

    assert cli._resolve_repo(manager, None) == "b"
    assert captured["values"] == ["a", "b"]


def test_dismissing_the_picker_exits(monkeypatch):
    manager = FakeManager([Status("a", 1), Status("b", 2)])

    class P:
        def ask(self):
            return None

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.questionary, "select", lambda *a, **k: P())

    with pytest.raises(typer.Exit):
        cli._resolve_repo(manager, None)


def test_without_a_terminal_a_name_is_required(monkeypatch):
    manager = FakeManager([Status("a", 1), Status("b", 2)])
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    with pytest.raises(RepoMindError, match="Name a repository"):
        cli._resolve_repo(manager, None)


# -- version (item 9) -----------------------------------------------------


def test_version_is_reported():
    assert cli._version() != "unknown"


# -- zero-chunk warning ---------------------------------------------------


def test_empty_index_warns_instead_of_claiming_success(capsys):
    cli._print_index_stats({"chunks": 0, "files": 0})
    assert "No indexable files" in capsys.readouterr().out
