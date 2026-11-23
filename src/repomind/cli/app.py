"""RepoMind command line interface."""

from __future__ import annotations

import sys
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import questionary
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from repomind.config.settings import (
    API_KEY_ENV_VARS,
    PROVIDERS,
    Settings,
    config_file,
    env_file,
    get_api_key,
    load_settings,
    mask_secret,
    paths_for,
    save_settings,
    set_api_key,
)
from repomind.errors import RepoMindError, friendly_message
from repomind.providers import suggested_models

console = Console()
app = typer.Typer(help="Chat with code repositories using local or hosted LLMs.")
settings_app = typer.Typer(
    help="View and change RepoMind settings.",
    invoke_without_command=True,
)
app.add_typer(settings_app, name="settings")

LABEL_WIDTH = 18
ERASE = {"erase_when_done": True}
CUSTOM_MODEL = "__custom__"

MENU_FIELDS: Tuple[str, ...] = (
    "retrieval_k",
    "embed_batch_size",
    "temperature",
    "tracing_enabled",
    "chunk_size",
    "chunk_overlap",
)


def _version() -> str:
    """Installed package version."""
    try:
        from importlib.metadata import version

        return version("repomind")
    except Exception:
        return "unknown"


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", help="Show the version and exit.", is_eager=True
    ),
):
    """Chat with code repositories using local or hosted LLMs."""
    if version:
        console.print(f"repomind {_version()}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())
        raise typer.Exit()


def get_settings() -> Settings:
    """Load settings, turning config errors into clean CLI errors."""
    try:
        return load_settings()
    except ValueError as exc:
        console.print(f"[red]Invalid configuration:[/red] {exc}")
        raise typer.Exit(code=1)


def get_manager(settings: Optional[Settings] = None):
    """Build the repository manager lazily, never at import time."""
    from repomind.git.repository_manager import RepositoryManager

    return RepositoryManager(settings or get_settings())


def get_rag(settings: Optional[Settings] = None):
    """Build the RAG pipeline lazily, never at import time."""
    from repomind.rag.rag_pipeline import RAGPipeline

    return RAGPipeline(settings or get_settings())


def _fail(message: str) -> "typer.Exit":
    """Print an error and return an exit(1) to raise."""
    console.print(f"[red]Error:[/red] {message}", soft_wrap=True)
    return typer.Exit(code=1)


@contextmanager
def _handled(settings: Optional[Settings] = None):
    """Turn known provider failures into one actionable line."""
    try:
        yield
    except (typer.Exit, typer.Abort, KeyboardInterrupt):
        raise
    except (FileNotFoundError, FileExistsError, RepoMindError) as exc:
        raise _fail(str(exc))
    except Exception as exc:
        message = friendly_message(exc, settings)
        if message is None:
            raise
        raise _fail(message)


def _cancelled(answer) -> bool:
    """True when a prompt was dismissed or left blank."""
    if answer is None:
        return True
    return isinstance(answer, str) and not answer.strip()


def _resolve_repo(manager, repo: Optional[str], indexed_only: bool = False) -> str:
    """Return the named repository, or let the user pick one."""
    repositories = manager.list_repositories()
    if indexed_only:
        repositories = [r for r in repositories if r.indexed]

    if repo:
        return repo

    if not repositories:
        raise RepoMindError(
            "No repositories yet. Add one with 'repomind clone <url>'."
            if not indexed_only
            else "No indexed repositories yet. Add one with 'repomind clone <url>'."
        )

    if len(repositories) == 1:
        return repositories[0].name

    if not sys.stdin.isatty():
        raise RepoMindError("Name a repository, for example 'repomind list' to see them.")

    width = max(len(r.name) for r in repositories) + 2
    choice = questionary.select(
        "Which repository?",
        choices=[
            questionary.Choice(
                _row(
                    r.name,
                    f"{r.chunks} chunks" if r.indexed else "not indexed",
                    width,
                ),
                value=r.name,
            )
            for r in repositories
        ],
        **ERASE,
    ).ask()

    if _cancelled(choice):
        raise typer.Exit()
    return choice


def _row(label: str, value: str, width: int = LABEL_WIDTH) -> str:
    """One aligned menu row; always keeps a gap after a long label."""
    return f"{label.ljust(width)}  {value}" if len(label) >= width else f"{label.ljust(width)}{value}"


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or touching line ranges."""
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _print_sources(sources, base: Optional[Path] = None) -> None:
    """Show sources grouped by file, with merged line ranges."""
    if not sources:
        return

    grouped: "OrderedDict[str, List[Tuple[int, int]]]" = OrderedDict()
    for source in sources:
        grouped.setdefault(str(source.path), []).append(
            (source.start_line, source.end_line)
        )

    table = Table(title=f"Sources ({len(grouped)} files, {len(sources)} chunks)")
    table.add_column("File", style="cyan")
    table.add_column("Lines", style="yellow")

    for path, ranges in grouped.items():
        lines = ", ".join(f"{s}-{e}" for s, e in _merge_ranges(ranges))
        label = path
        if base is not None:
            absolute = (base / path).resolve()
            if absolute.exists():
                label = f"[link=file://{absolute}]{path}[/link]"
        table.add_row(label, lines)

    console.print(table)


def _print_context(sources) -> None:
    """Print the retrieved chunks themselves."""
    for index, source in enumerate(sources, start=1):
        console.print(
            Panel(
                source.text,
                title=f"[{index}] {source.path}:{source.start_line}-{source.end_line}",
                border_style="dim",
            )
        )


class _IndexProgress:
    """Stage label plus a chunk counter for an index run."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._progress: Optional[Progress] = None
        self._task = None

    def __enter__(self):
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.fields[detail]}"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        )
        self._progress.start()
        self._task = self._progress.add_task(self.name, total=None, detail="")
        return self

    def __exit__(self, *exc_info):
        if self._progress is not None:
            self._progress.stop()
        return False

    def stage(self, label: str) -> None:
        """Switch to a new stage."""
        if self._progress is not None:
            self._progress.update(
                self._task, description=f"{self.name}: {label}", total=None, detail=""
            )

    def progress(self, done: int, total: int) -> None:
        """Report embedding progress."""
        if self._progress is not None:
            self._progress.update(
                self._task, total=total, completed=done, detail=f"{done}/{total} chunks"
            )


def _print_index_stats(stats: dict) -> None:
    """Report what an index run stored."""
    if not stats["chunks"]:
        console.print(
            "[yellow]![/yellow] No indexable files found. RepoMind reads "
            "source and docs files; see 'Supported File Types' in the README.",
            soft_wrap=True,
        )
        return

    console.print(
        f"[green]✓[/green] Indexed [cyan]{stats['chunks']}[/cyan] chunks "
        f"from [cyan]{stats['files']}[/cyan] files"
    )


def _answer(
    rag,
    repo: str,
    question: str,
    history=None,
    stream: bool = True,
    show_context: bool = False,
) -> Optional[dict]:
    """Ask one question and render the answer, streaming when asked."""
    chunks, prompt = rag.prepare(repo, question, history)

    if not chunks:
        console.print(
            "[yellow]No matching code found in the index for that question.[/yellow]"
        )
        return None

    if show_context:
        _print_context(chunks)

    title = f"Answer [dim]({rag.settings.llm_provider}: {rag.settings.llm_model})[/dim]"

    if stream:
        pieces: List[str] = []
        with Live(console=console, refresh_per_second=12, transient=True) as live:
            def on_token(text: str) -> None:
                pieces.append(text)
                live.update(Panel(Markdown("".join(pieces)), title=title, border_style="green"))

            live.update(Panel("", title=title, border_style="green"))
            response = rag.generate(prompt, on_token)
        console.print(Panel(Markdown(response.text), title=title, border_style="green"))
    else:
        with console.status("Thinking..."):
            response = rag.generate(prompt)
        console.print(Panel(Markdown(response.text), title=title, border_style="green"))

    return {"answer": response.text, "sources": chunks}


@app.command(no_args_is_help=True)
def clone(url: str = typer.Argument(..., help="Git URL of the repository to clone.")):
    """Clone a repository and index it."""
    settings = get_settings()
    manager = get_manager(settings)
    name = manager.get_repo_name(url)

    with _handled(settings):
        with _IndexProgress(name) as progress:
            result = manager.clone(url, on_progress=progress.progress, on_stage=progress.stage)

    console.print(f"[green]✓[/green] Cloned [cyan]{result['repo']}[/cyan]")
    _print_index_stats(result)


@app.command()
def pull(
    repo: Optional[str] = typer.Argument(None, help="Repository to update."),
    all_repos: bool = typer.Option(False, "--all", help="Update every cloned repository."),
    reindex: bool = typer.Option(True, "--reindex/--no-reindex", help="Re-index after pulling."),
):
    """Pull the latest changes for a repository and refresh its index."""
    settings = get_settings()
    manager = get_manager(settings)

    if all_repos:
        targets = [r.name for r in manager.list_repositories() if r.on_disk]
        if not targets:
            console.print("[yellow]No cloned repositories to update.[/yellow]")
            return
    else:
        with _handled(settings):
            targets = [_resolve_repo(manager, repo)]

    updated, unchanged, failed = [], [], []

    for name in targets:
        try:
            with _IndexProgress(name) as progress:
                result = manager.pull(
                    name,
                    reindex=reindex,
                    on_progress=progress.progress,
                    on_stage=progress.stage,
                )
        except Exception as exc:
            message = friendly_message(exc, settings) or str(exc)
            console.print(f"[red]✗[/red] [cyan]{name}[/cyan]: {message}", soft_wrap=True)
            failed.append(name)
            continue

        if not result["changed"]:
            console.print(
                f"[green]✓[/green] [cyan]{name}[/cyan] already up to date "
                f"({result['after']})"
            )
            unchanged.append(name)
            continue

        updated.append(name)
        console.print(
            f"[green]✓[/green] [cyan]{name}[/cyan] updated "
            f"{result['before']} → {result['after']} "
            f"({result['commits']} new commit{'s' if result['commits'] != 1 else ''})"
        )
        if result["reindexed"]:
            _print_index_stats(result)
        else:
            console.print(
                f"[yellow]![/yellow] Index not refreshed. "
                f"Run 'repomind reindex {name}' when ready."
            )

    if len(targets) > 1:
        console.print(
            f"\n[bold]{len(updated)} updated[/bold], {len(unchanged)} already current"
            + (f", [red]{len(failed)} failed[/red]" if failed else "")
        )

    if failed:
        raise typer.Exit(code=1)


@app.command()
def reindex(repo: Optional[str] = typer.Argument(None, help="Repository to re-index.")):
    """Rebuild a repository's index from what is on disk."""
    settings = get_settings()
    manager = get_manager(settings)

    with _handled(settings):
        name = _resolve_repo(manager, repo)
        with _IndexProgress(name) as progress:
            result = manager.reindex(
                name, on_progress=progress.progress, on_stage=progress.stage
            )

    if result["removed"]:
        console.print(f"[dim]Removed {result['removed']} stale chunks[/dim]")
    _print_index_stats(result)


@app.command()
def ask(
    repo: Optional[str] = typer.Argument(None, help="Indexed repository to query."),
    question: Optional[List[str]] = typer.Argument(
        None, help="Your question; quotes are optional."
    ),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream the answer."),
    show_context: bool = typer.Option(
        False, "--show-context", help="Print the retrieved chunks before answering."
    ),
):
    """Ask a question about an indexed repository."""
    settings = get_settings()
    manager = get_manager(settings)

    with _handled(settings):
        name = _resolve_repo(manager, repo, indexed_only=True)

        if not manager.vector_store.count_for_repo(name):
            raise RepoMindError(
                f"Repository '{name}' has no indexed chunks. "
                f"Run 'repomind reindex {name}' first."
            )

        text = " ".join(question).strip() if question else ""
        if not text:
            if not sys.stdin.isatty():
                raise RepoMindError("Give a question, for example: repomind ask repo how does X work")
            asked = questionary.text("Your question", **ERASE).ask()
            if _cancelled(asked):
                raise typer.Exit()
            text = asked.strip()

        result = _answer(
            get_rag(settings), name, text, stream=stream, show_context=show_context
        )

    if result:
        _print_sources(result["sources"], manager.path_for(name))


@app.command()
def chat(
    repo: Optional[str] = typer.Argument(None, help="Indexed repository to chat with."),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream answers."),
    show_context: bool = typer.Option(
        False, "--show-context", help="Print retrieved chunks with each answer."
    ),
):
    """Ask follow-up questions in a conversation."""
    settings = get_settings()
    manager = get_manager(settings)

    with _handled(settings):
        name = _resolve_repo(manager, repo, indexed_only=True)

        if not manager.vector_store.count_for_repo(name):
            raise RepoMindError(
                f"Repository '{name}' has no indexed chunks. "
                f"Run 'repomind reindex {name}' first."
            )

    if not sys.stdin.isatty():
        raise _fail("Chat needs a terminal. Use 'repomind ask' instead.")

    rag = get_rag(settings)
    base = manager.path_for(name)
    history: List[Tuple[str, str]] = []

    console.print(
        Panel(
            f"Chatting with [cyan]{name}[/cyan] "
            f"[dim]({settings.llm_provider}: {settings.llm_model})[/dim]\n"
            "Type a question, or /help for commands.",
            border_style="blue",
        )
    )

    while True:
        question = questionary.text("you", qmark="›", **ERASE).ask()

        if question is None:
            break

        question = question.strip()
        if not question:
            continue

        if question in ("/exit", "/quit", "/q"):
            break
        if question == "/help":
            console.print(
                "[dim]/sources  show sources for the last answer\n"
                "/clear    forget the conversation so far\n"
                "/exit     leave[/dim]"
            )
            continue
        if question == "/clear":
            history.clear()
            console.print("[dim]Conversation cleared.[/dim]")
            continue
        if question == "/sources":
            if history:
                _print_sources(history[-1][2] if len(history[-1]) > 2 else [], base)
            else:
                console.print("[dim]Nothing asked yet.[/dim]")
            continue

        console.print(f"[bold]›[/bold] {question}")

        try:
            with _handled(settings):
                result = _answer(
                    rag, name, question, history=[(q, a) for q, a, *_ in history],
                    stream=stream, show_context=show_context,
                )
        except typer.Exit:
            continue

        if result:
            _print_sources(result["sources"], base)
            history.append((question, result["answer"], result["sources"]))

    console.print("[dim]Bye.[/dim]")


@app.command("list")
def list_repos():
    """List repositories on disk and their index status."""
    manager = get_manager()
    repositories = manager.list_repositories()

    if not repositories:
        console.print("[yellow]No repositories yet. Start with 'repomind clone <url>'.[/yellow]")
        return

    table = Table(title=f"Repositories [dim]({manager.paths.home})[/dim]")
    table.add_column("Repository", style="cyan")
    table.add_column("On disk")
    table.add_column("Chunks", justify="right")
    table.add_column("Status")

    for repo in repositories:
        if not repo.on_disk:
            status = "[yellow]indexed, not cloned[/yellow]"
        elif repo.indexed:
            status = "[green]indexed[/green]"
        else:
            status = "[red]not indexed[/red]"

        table.add_row(repo.name, "yes" if repo.on_disk else "no", str(repo.chunks), status)

    console.print(table)


@app.command()
def delete(
    repo: Optional[str] = typer.Argument(None, help="Repository to delete."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
):
    """Delete a repository from disk and from the index."""
    settings = get_settings()
    manager = get_manager(settings)

    with _handled(settings):
        name = _resolve_repo(manager, repo)

        if not yes:
            if not sys.stdin.isatty():
                raise RepoMindError("Pass --yes to delete without a terminal.")
            confirmed = questionary.confirm(
                f"Delete '{name}' from disk and remove its chunks from the index?",
                default=False,
                **ERASE,
            ).ask()
            if not confirmed:
                console.print("[dim]Cancelled.[/dim]")
                raise typer.Exit()

        result = manager.delete(name)

    console.print(
        f"[green]✓[/green] Deleted [cyan]{name}[/cyan] "
        f"({result['chunks_removed']} chunks removed)"
    )


@app.command()
def info(repo: Optional[str] = typer.Argument(None, help="Repository to inspect.")):
    """Show details about a repository."""
    settings = get_settings()
    manager = get_manager(settings)

    with _handled(settings):
        name = _resolve_repo(manager, repo)
        data = manager.info(name)

    table = Table(title=f"Repository: {name}")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    for label, key in (
        ("Path", "path"),
        ("Branch", "branch"),
        ("Commit", "commit"),
        ("Files on disk", "files"),
        ("Indexable files", "indexable_files"),
        ("Indexed chunks", "chunks"),
        ("Collection", "collection"),
    ):
        table.add_row(label, str(data[key]))
    console.print(table)


def _apply(settings: Settings, changes: Dict[str, object]) -> Optional[Settings]:
    """Validate changes, returning new settings or None when invalid."""
    try:
        return Settings(**{**settings.model_dump(), **changes})
    except ValidationError as exc:
        for error in exc.errors():
            console.print(f"  [red]✗[/red] {error['msg']}")
        return None
    except Exception as exc:
        console.print(f"  [red]✗[/red] {exc}")
        return None


def _ask_number(label: str, current, cast):
    """Prompt for a number, returning None when cancelled or unchanged."""
    answer = questionary.text(label, default=str(current), **ERASE).ask()
    if _cancelled(answer):
        return None
    answer = answer.strip()
    if answer == str(current):
        return None
    try:
        return cast(answer)
    except ValueError:
        console.print(f"  [red]✗[/red] '{answer}' is not a number.")
        return None


def _choose_provider(kind: str, current: str) -> Optional[str]:
    """Arrow-key provider picker; None when dismissed."""
    answer = questionary.select(
        f"Which provider should handle {kind}?",
        choices=[
            questionary.Choice(
                title="ollama   (local, no API key)"
                if p == "ollama"
                else "openai   (hosted, needs an API key)",
                value=p,
            )
            for p in PROVIDERS
        ],
        default=current,
        **ERASE,
    ).ask()

    return answer if answer in PROVIDERS else None


def _choose_model(provider: str, kind: str, current: str, settings: Settings):
    """Pick a model from what the provider offers, or type one."""
    available = suggested_models(provider, kind, settings)

    if not available:
        answer = questionary.text(f"{provider} {kind} model", default=current, **ERASE).ask()
        return None if _cancelled(answer) else answer.strip()

    choices = [questionary.Choice(name, value=name) for name in available]
    if current not in available:
        choices.insert(0, questionary.Choice(f"{current}  (current)", value=current))
    choices.append(questionary.Choice("Enter a different name...", value=CUSTOM_MODEL))

    picked = questionary.select(
        f"Which {provider} {kind} model?",
        choices=choices,
        default=current if current in available else None,
        **ERASE,
    ).ask()

    if _cancelled(picked):
        return None

    if picked == CUSTOM_MODEL:
        answer = questionary.text(f"{provider} {kind} model", default=current, **ERASE).ask()
        return None if _cancelled(answer) else answer.strip()

    return picked


def _edit_answers(settings: Settings) -> Optional[Settings]:
    """Choose the provider and model that answer questions."""
    provider = _choose_provider("answers", settings.llm_provider)
    if provider is None:
        return None

    field = f"{provider}_llm_model"
    model = _choose_model(provider, "chat", getattr(settings, field), settings)
    if _cancelled(model):
        return None

    return _apply(settings, {"llm_provider": provider, field: model})


def _edit_embeddings(settings: Settings) -> Optional[Settings]:
    """Choose the provider and model that create embeddings."""
    provider = _choose_provider("embeddings", settings.embedding_provider)
    if provider is None:
        return None

    field = f"{provider}_embedding_model"
    model = _choose_model(provider, "embedding", getattr(settings, field), settings)
    if _cancelled(model):
        return None

    updated = _apply(settings, {"embedding_provider": provider, field: model})
    if updated is not None and updated.collection_name != settings.collection_name:
        console.print(
            f"  [yellow]![/yellow] Now using collection "
            f"'{updated.collection_name}'. Re-index to query under it.",
            soft_wrap=True,
        )
    return updated


def _edit_chunking(settings: Settings) -> Optional[Settings]:
    """Set chunk size and overlap together, since they validate as a pair."""
    size = questionary.text(
        "Lines per chunk", default=str(settings.chunk_size), **ERASE
    ).ask()
    if _cancelled(size):
        return None
    overlap = questionary.text(
        "Overlapping lines", default=str(settings.chunk_overlap), **ERASE
    ).ask()
    if _cancelled(overlap):
        return None

    try:
        changes = {"chunk_size": int(size.strip()), "chunk_overlap": int(overlap.strip())}
    except ValueError:
        console.print("  [red]✗[/red] Both values must be whole numbers.")
        return None

    return _apply(settings, changes)


def _edit_api_key() -> None:
    """Prompt for an API key and store it."""
    providers = list(API_KEY_ENV_VARS)
    provider = (
        providers[0]
        if len(providers) == 1
        else questionary.select("Which provider?", choices=providers, **ERASE).ask()
    )
    if provider not in API_KEY_ENV_VARS:
        return

    key = questionary.password(f"{provider} API key", **ERASE).ask()
    if _cancelled(key):
        console.print("  [dim]Unchanged.[/dim]")
        return

    path = set_api_key(provider, key)
    console.print(
        f"  [green]✓[/green] Saved API key to [dim]{path}[/dim] (permissions 600)",
        soft_wrap=True,
    )


def _settings_menu(settings: Settings, cursor: Optional[str] = None) -> Optional[str]:
    """Show the main menu and return the chosen action."""
    return questionary.select(
        "RepoMind settings",
        choices=[
            questionary.Choice(
                _row("Answers", f"{settings.llm_provider} / {settings.llm_model}"),
                value="answers",
            ),
            questionary.Choice(
                _row(
                    "Embeddings",
                    f"{settings.embedding_provider} / {settings.embedding_model}",
                ),
                value="embeddings",
            ),
            questionary.Choice(
                _row("OpenAI API key", mask_secret(get_api_key("openai"))),
                value="key",
            ),
            questionary.Separator(),
            questionary.Choice(
                _row("Chunks retrieved", str(settings.retrieval_k)), value="retrieval_k"
            ),
            questionary.Choice(
                _row(
                    "Chunking",
                    f"{settings.chunk_size} lines, {settings.chunk_overlap} overlap",
                ),
                value="chunking",
            ),
            questionary.Choice(
                _row("Embedding batch", str(settings.embed_batch_size)),
                value="embed_batch_size",
            ),
            questionary.Choice(
                _row("Temperature", str(settings.temperature)), value="temperature"
            ),
            questionary.Choice(
                _row("Phoenix tracing", "on" if settings.tracing_enabled else "off"),
                value="tracing_enabled",
            ),
            questionary.Separator(),
            questionary.Choice("Save and exit", value="save"),
            questionary.Choice("Exit without saving", value="quit"),
        ],
        instruction="(use arrow keys, Enter to select)",
        default=cursor,
        **ERASE,
    ).ask()


def _interactive_settings() -> None:
    """Arrow-key settings editor."""
    if not sys.stdin.isatty():
        console.print(
            "[yellow]Not a terminal.[/yellow] Use 'repomind settings show' or "
            "'repomind settings set <key> <value>'."
        )
        raise typer.Exit(code=1)

    settings = get_settings()
    original = settings.model_dump()
    cursor = None

    while True:
        action = _settings_menu(settings, cursor)

        if _cancelled(action) or action == "quit":
            if settings.model_dump() != original:
                console.print("[dim]Discarded changes.[/dim]")
            return

        if action == "save":
            break

        cursor = action

        if action == "key":
            _edit_api_key()
            continue

        if action == "answers":
            updated = _edit_answers(settings)
        elif action == "embeddings":
            updated = _edit_embeddings(settings)
        elif action == "chunking":
            updated = _edit_chunking(settings)
        elif action == "tracing_enabled":
            enabled = questionary.confirm(
                "Send traces to Phoenix?", default=settings.tracing_enabled, **ERASE
            ).ask()
            updated = (
                None if enabled is None else _apply(settings, {"tracing_enabled": enabled})
            )
        elif action == "temperature":
            value = _ask_number("Temperature", settings.temperature, float)
            updated = None if value is None else _apply(settings, {"temperature": value})
        else:
            value = _ask_number(action.replace("_", " "), getattr(settings, action), int)
            updated = None if value is None else _apply(settings, {action: value})

        if updated is not None:
            settings = updated

    if settings.model_dump() == original:
        console.print("[dim]No changes.[/dim]")
        return

    path = save_settings(settings)
    console.print(f"[green]✓[/green] Saved to [dim]{path}[/dim]", soft_wrap=True)

    if "openai" in (settings.llm_provider, settings.embedding_provider):
        if not get_api_key("openai"):
            console.print(
                "[yellow]![/yellow] OpenAI selected but no API key is set. "
                "Run 'repomind settings' and choose 'OpenAI API key'.",
                soft_wrap=True,
            )


@settings_app.callback()
def settings_main(ctx: typer.Context):
    """View and change RepoMind settings."""
    if ctx.invoked_subcommand is None:
        _interactive_settings()


@settings_app.command("show")
def settings_show():
    """Show the active configuration."""
    settings = get_settings()
    paths = paths_for(settings)

    table = Table(title="RepoMind settings")
    table.add_column("Setting", style="cyan")
    table.add_column("Value")

    for name, value in (
        ("llm_provider", settings.llm_provider),
        ("llm model", settings.llm_model),
        ("embedding_provider", settings.embedding_provider),
        ("embedding model", settings.embedding_model),
        ("temperature", str(settings.temperature)),
        ("chunk_size", str(settings.chunk_size)),
        ("chunk_overlap", str(settings.chunk_overlap)),
        ("embed_batch_size", str(settings.embed_batch_size)),
        ("retrieval_k", str(settings.retrieval_k)),
        ("tracing_enabled", str(settings.tracing_enabled)),
    ):
        table.add_row(name, value)

    table.add_section()
    for provider in API_KEY_ENV_VARS:
        table.add_row(f"{provider} api key", mask_secret(get_api_key(provider)))

    table.add_section()
    table.add_row("collection", settings.collection_name)
    table.add_row("data home", str(paths.home))
    table.add_row("config file", str(config_file()))
    table.add_row("secrets file", str(env_file()))

    console.print(table)


@settings_app.command("set", no_args_is_help=True)
def settings_set(
    key: str = typer.Argument(..., help="Setting name, e.g. llm_provider."),
    value: str = typer.Argument(..., help="New value."),
):
    """Change one setting and save it."""
    settings = get_settings()

    if key not in Settings.model_fields:
        valid = ", ".join(sorted(Settings.model_fields))
        raise _fail(f"Unknown setting '{key}'.\nValid settings: {valid}")

    updated = _apply(settings, {key: value})
    if updated is None:
        raise typer.Exit(code=1)

    path = save_settings(updated)
    console.print(f"[green]✓[/green] {key} = [cyan]{getattr(updated, key)}[/cyan]")
    console.print(f"[dim]Saved to {path}[/dim]", soft_wrap=True)

    if key == "embedding_provider" or key.endswith("embedding_model"):
        console.print(
            f"[yellow]![/yellow] Embeddings changed; this uses collection "
            f"'{updated.collection_name}'. Re-index with 'repomind reindex <repo>'.",
            soft_wrap=True,
        )
    if updated.llm_provider == "openai" and not get_api_key("openai"):
        console.print(
            "[yellow]![/yellow] No OpenAI API key set. Run 'repomind settings set-key'."
        )


@settings_app.command("set-key")
def settings_set_key(
    provider: str = typer.Option("openai", help="Provider the key belongs to."),
    key: Optional[str] = typer.Option(None, help="The key; omit to be prompted."),
):
    """Store a provider API key in the secrets file."""
    if provider not in API_KEY_ENV_VARS:
        raise _fail(
            f"Provider '{provider}' does not use an API key. "
            f"Providers with keys: {', '.join(API_KEY_ENV_VARS)}"
        )

    if not key:
        key = questionary.password(f"{provider} API key", **ERASE).ask()
    if _cancelled(key):
        raise _fail("No key given.")

    try:
        path = set_api_key(provider, key)
    except ValueError as exc:
        raise _fail(str(exc))

    console.print(
        f"[green]✓[/green] Saved {provider} API key to [dim]{path}[/dim]", soft_wrap=True
    )
    console.print("[dim]File permissions set to owner-only (600).[/dim]")


@settings_app.command("providers")
def settings_providers():
    """List providers and the models available from each."""
    settings = get_settings()

    table = Table(title="Providers")
    table.add_column("Provider", style="cyan")
    table.add_column("API key")
    table.add_column("Available models")

    for provider in PROVIDERS:
        models = suggested_models(provider, "llm", settings)
        embeds = suggested_models(provider, "embedding", settings)
        names = sorted(set(models) | set(embeds))
        table.add_row(
            provider,
            API_KEY_ENV_VARS.get(provider) or "not required (local)",
            "\n".join(names) if names else "[dim]none found[/dim]",
        )

    console.print(table)


@settings_app.command("path")
def settings_path():
    """Show where configuration and data live."""
    settings = get_settings()
    console.print(f"config file:  {config_file()}")
    console.print(f"secrets file: {env_file()}")
    console.print(f"data home:    {paths_for(settings).home}")
