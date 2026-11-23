"""Interactive settings editor."""

import json

import pytest
import typer

from repomind.cli import app as cli
from repomind.config.settings import Settings


class FakePrompt:
    """Stands in for a questionary prompt object."""

    def __init__(self, answer):
        self.answer = answer

    def ask(self):
        return self.answer


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Isolated config directory with a pretend TTY."""
    monkeypatch.setenv("REPOMIND_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    return tmp_path


@pytest.fixture
def answers(monkeypatch):
    """Script the editor's prompts in order."""
    queue = []
    asked = []

    def responder(kind):
        def prompt(message, *args, **kwargs):
            asked.append((kind, message))
            if not queue:
                raise AssertionError(f"unscripted {kind} prompt: {message}")
            return FakePrompt(queue.pop(0))

        return prompt

    for kind in ("select", "text", "password", "confirm"):
        monkeypatch.setattr(cli.questionary, kind, responder(kind))

    def load(*values):
        queue.extend(values)
        return asked

    return load


# -- validation ----------------------------------------------------------


def test_valid_change_is_applied():
    assert _provider(cli._apply(Settings(), {"llm_provider": "openai"})) == "openai"


def _provider(settings):
    return settings.llm_provider


def test_invalid_changes_are_refused():
    assert cli._apply(Settings(), {"chunk_overlap": 999}) is None
    assert cli._apply(Settings(), {"chunk_size": "abc"}) is None
    assert cli._apply(Settings(), {"llm_provider": "claude"}) is None


def test_paired_change_validates_together():
    # chunk_size and overlap are validated as a pair, so both move at once.
    updated = cli._apply(Settings(), {"chunk_size": 100, "chunk_overlap": 50})
    assert (updated.chunk_size, updated.chunk_overlap) == (100, 50)


def test_menu_fields_exist_on_the_model():
    for field in cli.MENU_FIELDS:
        assert field in Settings.model_fields


# -- sessions -------------------------------------------------------------


def test_answers_provider_and_model(config, answers):
    answers("answers", "openai", "gpt-4o", "save")
    cli._interactive_settings()

    assert json.loads((config / "config.json").read_text()) == {
        "llm_provider": "openai",
        "openai_llm_model": "gpt-4o",
    }


def test_embeddings_change_is_saved(config, answers):
    answers("embeddings", "openai", "text-embedding-3-large", "save")
    cli._interactive_settings()

    stored = json.loads((config / "config.json").read_text())
    assert stored["embedding_provider"] == "openai"
    assert stored["openai_embedding_model"] == "text-embedding-3-large"


def test_scalar_field_is_saved(config, answers):
    answers("retrieval_k", "25", "save")
    cli._interactive_settings()
    assert json.loads((config / "config.json").read_text()) == {"retrieval_k": 25}


def test_chunking_pair_is_saved(config, answers):
    answers("chunking", "60", "20", "save")
    cli._interactive_settings()
    assert json.loads((config / "config.json").read_text()) == {
        "chunk_size": 60,
        "chunk_overlap": 20,
    }


def test_tracing_toggle_is_saved(config, answers):
    answers("tracing_enabled", False, "save")
    cli._interactive_settings()
    assert json.loads((config / "config.json").read_text()) == {"tracing_enabled": False}


def test_quit_discards_changes(config, answers):
    answers("retrieval_k", "25", "quit")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_cancelling_the_menu_discards(config, answers):
    # Ctrl-C / Esc makes questionary return None.
    answers(None)
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_cancelling_a_field_returns_to_the_menu(config, answers):
    answers("retrieval_k", None, "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_saving_without_changes_writes_nothing(config, answers):
    answers("save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_invalid_value_is_not_saved(config, answers):
    answers("chunking", "10", "50", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_non_numeric_value_is_not_saved(config, answers):
    answers("retrieval_k", "abc", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_api_key_stored_from_menu(config, answers):
    answers("key", "sk-from-menu", "save")
    cli._interactive_settings()

    assert "OPENAI_API_KEY=sk-from-menu" in (config / ".env").read_text()
    assert oct((config / ".env").stat().st_mode)[-3:] == "600"


def test_blank_api_key_leaves_file_alone(config, answers):
    answers("key", "  ", "save")
    cli._interactive_settings()
    assert not (config / ".env").exists()


def test_menu_shows_current_values(config, answers):
    asked = answers("save")
    cli._interactive_settings()

    menu = [message for kind, message in asked if kind == "select"]
    assert menu == ["RepoMind settings"]


def test_non_tty_refuses_with_guidance(config, monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    with pytest.raises(typer.Exit):
        cli._interactive_settings()


# -- dismissed prompts (Esc returns '' from questionary, not None) --------


def test_blank_select_is_treated_as_cancel(config, answers):
    # Esc then Enter makes questionary return '' instead of None. Using that
    # as a provider built the field name '_embedding_model' and crashed.
    answers("", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_blank_provider_does_not_reach_a_field_name(config, answers):
    answers("embeddings", "", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_blank_provider_on_answers_is_safe(config, answers):
    answers("answers", "", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(
        cli.questionary, "select", lambda *a, **k: FakePrompt("not-a-provider")
    )
    assert cli._choose_provider("answers", "ollama") is None


def test_blank_model_name_is_not_saved(config, answers):
    answers("answers", "openai", "   ", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_blank_chunking_value_is_safe(config, answers):
    answers("chunking", "", "save")
    cli._interactive_settings()
    assert not (config / "config.json").exists()


def test_blank_api_key_provider_is_safe(config, answers, monkeypatch):
    monkeypatch.setitem(cli.API_KEY_ENV_VARS, "other", "OTHER_KEY")
    answers("key", "", "save")
    cli._interactive_settings()
    assert not (config / ".env").exists()


def test_empty_model_name_fails_validation():
    # Defence in depth: the model itself refuses a blank model name.
    assert cli._apply(Settings(), {"ollama_llm_model": ""}) is None
