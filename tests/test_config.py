"""Settings, paths and secrets."""

import json

import pytest
from pydantic import ValidationError

from repomind.config import settings as cfg
from repomind.config.settings import Settings


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Settings(not_a_setting=1)


def test_unknown_provider_rejected():
    with pytest.raises(ValidationError):
        Settings(llm_provider="claude")


def test_provider_is_normalised():
    assert Settings(llm_provider="  OpenAI ").llm_provider == "openai"


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(chunk_size=10, chunk_overlap=10)


def test_active_model_follows_provider():
    assert Settings(llm_provider="ollama").llm_model == "qwen2.5-coder:7b"
    assert Settings(llm_provider="openai").llm_model == "gpt-4o-mini"


def test_default_embedding_keeps_legacy_collection():
    # Existing indexes must stay readable after the provider work.
    assert Settings().collection_name == "repomind"


def test_each_embedding_model_gets_its_own_collection():
    # Models differ in vector width, so they must not share a collection.
    openai = Settings(embedding_provider="openai").collection_name
    other = Settings(ollama_embedding_model="mxbai-embed-large").collection_name
    assert openai == "repomind__openai__text-embedding-3-small"
    assert other == "repomind__ollama__mxbai-embed-large"
    assert len({openai, other, "repomind"}) == 3


def test_llm_switch_does_not_change_collection():
    assert Settings(llm_provider="openai").collection_name == "repomind"


def test_env_overrides_stored_settings(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"llm_provider": "openai"}))
    monkeypatch.setenv("REPOMIND_LLM_PROVIDER", "ollama")
    assert cfg.load_settings(path).llm_provider == "ollama"


def test_invalid_json_reports_the_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        cfg.load_settings(path)


def test_save_keeps_only_non_defaults(tmp_path):
    path = tmp_path / "config.json"
    cfg.save_settings(Settings(llm_provider="openai"), path)
    assert json.loads(path.read_text()) == {"llm_provider": "openai"}


def test_home_discovered_by_walking_up(tmp_path, monkeypatch):
    # Bug 2: the command must work from a subdirectory, not just the root.
    project = tmp_path / "project"
    (project / "repositories").mkdir(parents=True)
    (project / "database").mkdir()
    nested = project / "a" / "b"
    nested.mkdir(parents=True)

    monkeypatch.delenv("REPOMIND_HOME", raising=False)
    monkeypatch.chdir(nested)
    assert cfg.resolve_home(Settings()) == project.resolve()


def test_home_env_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("REPOMIND_HOME", str(tmp_path))
    assert cfg.resolve_home(Settings(home=tmp_path / "other")) == tmp_path.resolve()


def test_home_falls_back_outside_a_project(tmp_path, monkeypatch):
    monkeypatch.delenv("REPOMIND_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    assert cfg.resolve_home(Settings()).name == ".repomind"


def test_api_key_round_trip_is_owner_only(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = tmp_path / ".env"
    cfg.set_api_key("openai", "sk-secret-value", path)

    assert oct(path.stat().st_mode)[-3:] == "600"
    assert cfg.get_api_key("openai") == "sk-secret-value"


def test_api_key_replaces_rather_than_appends(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = tmp_path / ".env"
    cfg.set_api_key("openai", "sk-first", path)
    cfg.set_api_key("openai", "sk-second", path)

    lines = [l for l in path.read_text().splitlines() if l.startswith("OPENAI_API_KEY=")]
    assert lines == ["OPENAI_API_KEY=sk-second"]


def test_empty_api_key_rejected(tmp_path):
    with pytest.raises(ValueError):
        cfg.set_api_key("openai", "   ", tmp_path / ".env")


def test_provider_without_keys_rejected(tmp_path):
    with pytest.raises(ValueError):
        cfg.set_api_key("ollama", "x", tmp_path / ".env")


def test_missing_key_error_is_actionable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cfg, "load_env_files", lambda: None)
    with pytest.raises(RuntimeError, match="set-key"):
        cfg.require_api_key("openai")


def test_mask_never_reveals_the_key():
    masked = cfg.mask_secret("sk-abcdefghijklmnop")
    assert "abcdefghij" not in masked
    assert masked.endswith("mnop)")
    assert cfg.mask_secret(None) == "not set"
    assert cfg.mask_secret("short") == "set (****)"
