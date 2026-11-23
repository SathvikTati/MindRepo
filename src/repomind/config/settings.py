"""Settings, paths and secrets. Settings persist as JSON; secrets never do."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

Provider = str

PROVIDERS = ("ollama", "openai")

ENV_PREFIX = "REPOMIND_"
CONFIG_DIR_ENV = "REPOMIND_CONFIG_DIR"
HOME_ENV = "REPOMIND_HOME"
CONFIG_FILENAME = "config.json"
ENV_FILENAME = ".env"

API_KEY_ENV_VARS: Dict[str, str] = {"openai": "OPENAI_API_KEY"}

LEGACY_COLLECTION = "repomind"
LEGACY_EMBEDDING = ("ollama", "nomic-embed-text")


class Settings(BaseModel):
    """User-controlled behaviour. Contains no secrets."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    llm_provider: Provider = "ollama"
    embedding_provider: Provider = "ollama"

    ollama_llm_model: str = Field(default="qwen2.5-coder:7b", min_length=1)
    ollama_embedding_model: str = Field(default="nomic-embed-text", min_length=1)
    ollama_base_url: Optional[str] = None

    openai_llm_model: str = Field(default="gpt-4o-mini", min_length=1)
    openai_embedding_model: str = Field(default="text-embedding-3-small", min_length=1)
    openai_base_url: Optional[str] = None

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    home: Optional[Path] = None

    chunk_size: int = Field(default=30, gt=0)
    chunk_overlap: int = Field(default=10, ge=0)
    embed_batch_size: int = Field(default=64, gt=0)
    retrieval_k: int = Field(default=15, gt=0)

    tracing_enabled: bool = True
    phoenix_endpoint: str = "http://localhost:6006/v1/traces"

    @field_validator("llm_provider", "embedding_provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        normalised = value.strip().lower()
        if normalised not in PROVIDERS:
            raise ValueError(
                f"unknown provider {value!r}; choose one of {', '.join(PROVIDERS)}"
            )
        return normalised

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_fits(cls, value: int, info: Any) -> int:
        size = info.data.get("chunk_size")
        if size is not None and value >= size:
            raise ValueError(
                f"chunk_overlap ({value}) must be smaller than chunk_size ({size})"
            )
        return value

    @property
    def llm_model(self) -> str:
        """Model name for the active LLM provider."""
        return (
            self.openai_llm_model
            if self.llm_provider == "openai"
            else self.ollama_llm_model
        )

    @property
    def embedding_model(self) -> str:
        """Model name for the active embedding provider."""
        return (
            self.openai_embedding_model
            if self.embedding_provider == "openai"
            else self.ollama_embedding_model
        )

    @property
    def collection_name(self) -> str:
        """Per-model collection, since embedding models differ in dimensions."""
        pair = (self.embedding_provider, self.embedding_model)
        if pair == LEGACY_EMBEDDING:
            return LEGACY_COLLECTION
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", self.embedding_model).strip("-")
        return f"{LEGACY_COLLECTION}__{self.embedding_provider}__{slug}"

    def api_key_env_var(self, provider: Optional[str] = None) -> Optional[str]:
        """Environment variable holding a provider's API key."""
        return API_KEY_ENV_VARS.get(provider or self.llm_provider)

    def requires_api_key(self) -> bool:
        """True when either active provider needs a key."""
        return any(
            p in API_KEY_ENV_VARS for p in (self.llm_provider, self.embedding_provider)
        )


def config_dir() -> Path:
    """Directory holding config.json and the secrets .env."""
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "repomind"


def config_file() -> Path:
    """Path to config.json."""
    return config_dir() / CONFIG_FILENAME


def env_file() -> Path:
    """Path to the secrets .env."""
    return config_dir() / ENV_FILENAME


def discover_home(start: Optional[Path] = None) -> Optional[Path]:
    """Walk up for a directory holding both repositories/ and database/."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "repositories").is_dir() and (candidate / "database").is_dir():
            return candidate
    return None


def resolve_home(settings: Optional[Settings] = None) -> Path:
    """REPOMIND_HOME > configured home > discovered project > ~/.repomind."""
    override = os.environ.get(HOME_ENV)
    if override:
        return Path(override).expanduser().resolve()

    if settings is not None and settings.home is not None:
        return settings.home.expanduser().resolve()

    discovered = discover_home()
    if discovered is not None:
        return discovered

    return Path.home() / ".repomind"


class Paths:
    """Absolute locations for RepoMind's data."""

    def __init__(self, home: Path) -> None:
        self.home = home

    @property
    def repositories(self) -> Path:
        """Directory holding cloned repositories."""
        return self.home / "repositories"

    @property
    def database(self) -> Path:
        """Directory holding the Chroma database."""
        return self.home / "database"

    def repository(self, repo: str) -> Path:
        """Path to one cloned repository."""
        return self.repositories / repo

    def ensure(self) -> "Paths":
        """Create the data directories if missing."""
        self.repositories.mkdir(parents=True, exist_ok=True)
        self.database.mkdir(parents=True, exist_ok=True)
        return self


def paths_for(settings: Optional[Settings] = None) -> Paths:
    """Resolve data paths for these settings."""
    return Paths(resolve_home(settings))


def _env_overrides() -> Dict[str, Any]:
    """Collect REPOMIND_* overrides that map onto settings fields."""
    overrides: Dict[str, Any] = {}
    for field in Settings.model_fields:
        raw = os.environ.get(f"{ENV_PREFIX}{field.upper()}")
        if raw is None or raw == "":
            continue
        overrides[field] = raw
    overrides.pop("home", None)
    return overrides


def load_env_files() -> None:
    """Load .env files; real environment variables always win."""
    if load_dotenv is None:  # pragma: no cover
        return
    local = Path.cwd() / ".env"
    if local.is_file():
        load_dotenv(local, override=False)
    user = env_file()
    if user.is_file():
        load_dotenv(user, override=False)


def load_settings(path: Optional[Path] = None) -> Settings:
    """Load settings from disk with environment overrides applied."""
    load_env_files()

    target = path or config_file()
    stored: Dict[str, Any] = {}
    if target.is_file():
        try:
            stored = json.loads(target.read_text(encoding="utf-8")) or {}
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{target} is not valid JSON ({exc.msg} at line {exc.lineno}). "
                "Fix or delete the file."
            ) from exc
        if not isinstance(stored, dict):
            raise ValueError(f"{target} must contain a JSON object.")

    stored.update(_env_overrides())
    return Settings(**stored)


def save_settings(settings: Settings, path: Optional[Path] = None) -> Path:
    """Persist non-default settings as JSON."""
    target = path or config_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = settings.model_dump(exclude_defaults=True, mode="json")
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def get_api_key(provider: str) -> Optional[str]:
    """Return a provider's API key, or None when unset."""
    env_var = API_KEY_ENV_VARS.get(provider)
    if env_var is None:
        return None
    load_env_files()
    key = os.environ.get(env_var)
    return key.strip() or None if key else None


def require_api_key(provider: str) -> str:
    """Return a provider's API key or raise an actionable error."""
    key = get_api_key(provider)
    if key:
        return key
    env_var = API_KEY_ENV_VARS.get(provider, "")
    raise RuntimeError(
        f"No API key configured for provider '{provider}'. "
        f"Set it with 'repomind settings set-key --provider {provider}' "
        f"or export {env_var}."
    )


def set_api_key(provider: str, key: str, path: Optional[Path] = None) -> Path:
    """Write an API key to the secrets .env with owner-only permissions."""
    env_var = API_KEY_ENV_VARS.get(provider)
    if env_var is None:
        raise ValueError(f"Provider '{provider}' does not use an API key.")

    key = key.strip()
    if not key:
        raise ValueError("API key must not be empty.")

    target = path or env_file()
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    if target.is_file():
        lines = [
            line
            for line in target.read_text(encoding="utf-8").splitlines()
            if not line.startswith(f"{env_var}=")
        ]
    lines.append(f"{env_var}={key}")

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.chmod(stat.S_IRUSR | stat.S_IWUSR)

    os.environ[env_var] = key
    return target


def mask_secret(value: Optional[str]) -> str:
    """Render a secret safely; never returns the full value."""
    if not value:
        return "not set"
    if len(value) <= 8:
        return "set (****)"
    return f"set (****{value[-4:]})"
