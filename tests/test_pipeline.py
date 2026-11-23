"""Reader, parser, chunker, embeddings and store behaviour."""

from pathlib import Path

import pytest

from repomind.chunker.text_chunker import TextChunker
from repomind.config.settings import Settings
from repomind.embeddings import embedding_generator as eg
from repomind.embeddings.embedding_generator import EmbeddingGenerator
from repomind.languages import LANGUAGES_BY_EXTENSION, language_for, supported_extensions
from repomind.models.chunk import Chunk
from repomind.models.document import Document
from repomind.parser.document_parser import DocumentParser
from repomind.reader.repository_reader import RepositoryReader
from repomind.vectorstore.chroma_store import ChromaStore

from conftest import FakeEmbeddings


# -- languages: one list, no drift (bug 7) ------------------------------


def test_reader_and_parser_share_one_extension_list():
    for extension in supported_extensions():
        assert language_for(Path(f"f{extension}")) == LANGUAGES_BY_EXTENSION[extension]


def test_unknown_extension_falls_back():
    assert language_for(Path("f.xyz")) == "text"


# -- reader --------------------------------------------------------------


def test_reader_skips_vendored_and_unsupported(repo):
    found = {p.name for p in RepositoryReader().read(repo)}
    assert found == {"README.md", "main.py"}
    assert "dep.js" not in found      # node_modules
    assert "notes.txt" not in found   # unsupported extension
    assert "uv.lock" not in found     # ignored filename


# -- parser: repo identity from the root (bug 1) -------------------------


def test_repo_and_path_derive_from_the_root(repo):
    document = DocumentParser().parse(repo / "src" / "main.py", repo)
    assert document.metadata["repo"] == "myrepo"
    assert document.path == Path("src/main.py")


def test_absolute_paths_work(repo):
    document = DocumentParser().parse((repo / "README.md").resolve(), repo.resolve())
    assert document.metadata["repo"] == "myrepo"
    assert document.path == Path("README.md")


def test_cwd_does_not_affect_repo_name(repo, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = DocumentParser().parse(repo / "README.md", repo)
    monkeypatch.chdir(repo)
    second = DocumentParser().parse(repo / "README.md", repo)
    assert first.metadata["repo"] == second.metadata["repo"] == "myrepo"


def test_file_outside_the_repo_is_rejected(repo, tmp_path):
    (tmp_path / "stray.py").write_text("x = 1")
    with pytest.raises(ValueError, match="not inside repository"):
        DocumentParser().parse(tmp_path / "stray.py", repo)


# -- chunker -------------------------------------------------------------


def _document(content, repo="myrepo"):
    return Document(
        path=Path("f.py"), language="python", content=content, metadata={"repo": repo}
    )


def test_chunks_follow_size_and_overlap():
    chunks = TextChunker(chunk_size=10, overlap=2).chunk(
        _document("\n".join(str(i) for i in range(1, 21)))
    )
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 10), (9, 18), (17, 20)]


def test_blank_windows_are_skipped():
    assert TextChunker(chunk_size=5, overlap=0).chunk(_document("\n\n\n\n\n")) == []


def test_chunker_reads_settings():
    chunker = TextChunker(Settings(chunk_size=12, chunk_overlap=4))
    assert (chunker.chunk_size, chunker.overlap) == (12, 4)


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=5, overlap=5)


# -- embeddings: batching, retry, split (bug 8) --------------------------


def test_embedding_is_batched_not_per_chunk():
    fake = FakeEmbeddings()
    vectors = EmbeddingGenerator(embeddings=fake, batch_size=10).generate_many(["x"] * 25)
    assert len(vectors) == 25
    assert fake.batches == [10, 10, 5]


def test_progress_is_reported():
    seen = []
    EmbeddingGenerator(embeddings=FakeEmbeddings(), batch_size=10).generate_many(
        ["x"] * 25, on_progress=lambda done, total: seen.append((done, total))
    )
    assert seen == [(10, 25), (20, 25), (25, 25)]


def test_no_texts_makes_no_calls():
    fake = FakeEmbeddings()
    assert EmbeddingGenerator(embeddings=fake).generate_many([]) == []
    assert fake.calls == 0


def test_transient_failure_is_retried(monkeypatch):
    monkeypatch.setattr(eg, "RETRY_DELAY_SECONDS", 0)
    fake = FakeEmbeddings(fail_times=2)
    assert len(EmbeddingGenerator(embeddings=fake, batch_size=8).generate_many(["x"] * 8)) == 8


def test_oversized_batch_is_split(monkeypatch):
    monkeypatch.setattr(eg, "RETRY_DELAY_SECONDS", 0)
    fake = FakeEmbeddings(max_batch=2)
    vectors = EmbeddingGenerator(embeddings=fake, batch_size=8).generate_many(["x"] * 8)
    assert len(vectors) == 8
    assert min(fake.batches) <= 2


def test_permanent_failure_names_the_position(monkeypatch):
    monkeypatch.setattr(eg, "RETRY_DELAY_SECONDS", 0)
    fake = FakeEmbeddings(max_batch=0)
    with pytest.raises(RuntimeError, match="position"):
        EmbeddingGenerator(embeddings=fake, batch_size=2).generate_many(["a", "b"])


def test_vector_count_mismatch_is_fatal():
    class Short:
        def embed_documents(self, texts):
            return [[1.0]]

    with pytest.raises(RuntimeError, match="returned 1 vectors"):
        EmbeddingGenerator(embeddings=Short(), batch_size=4).generate_many(["a", "b"])


# -- store ---------------------------------------------------------------


def test_chunk_ids_include_the_repo():
    # Paths are now relative, so two repos can hold the same filename.
    def chunk(repo):
        return Chunk(repo=repo, text="t", path=Path("README.md"), start_line=1, end_line=5)

    assert ChromaStore.chunk_id(chunk("hr")) != ChromaStore.chunk_id(chunk("crm"))
