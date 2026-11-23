# RepoMind

RepoMind is a CLI-based Retrieval-Augmented Generation (RAG) application that allows you to chat with any GitHub repository using a local Large Language Model (LLM) running on Ollama.

The application clones a GitHub repository, indexes its source code, generates embeddings, stores them in a vector database, and answers natural language questions using semantic search and Retrieval-Augmented Generation (RAG).

Everything runs locally.

---

## Features

- Clone any public GitHub repository
- Interactive chat with follow-up questions
- Streaming answers
- Pull the latest changes and refresh the index
- Parse and index source code
- Intelligent chunking of repository files
- Switchable providers: Ollama (local) or OpenAI
- Batched embeddings with progress reporting
- ChromaDB vector database
- Semantic search
- RAG-based question answering
- Rich CLI interface
- Phoenix observability
- Runs fully local by default (no cloud APIs required)

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| Typer | CLI Framework |
| questionary | Interactive prompts |
| GitPython | Clone GitHub repositories |
| LangChain | Provider abstraction (LLM + embeddings) |
| Ollama | Local LLM & Embeddings |
| OpenAI | Optional hosted LLM & Embeddings |
| ChromaDB | Vector Database |
| Pydantic | Data Models |
| Rich | Beautiful CLI Output |
| Arize Phoenix | AI Observability |

---

## Project Architecture

```text
                   +----------------------+
                   |       CLI (Typer)    |
                   +----------+-----------+
                              |
                              |
                    repomind clone / ask
                              |
                              |
              +---------------+---------------+
              |                               |
              |                               |
      Clone Repository                 Ask Question
              |                               |
              |                               |
      Repository Reader                Generate Embedding
              |                               |
              |                               |
        Document Parser                Similarity Search
              |                               |
              |                               |
         Text Chunker                Retrieve Top K Chunks
              |                               |
              |                               |
    Generate Embeddings                Prompt Builder
              |                               |
              |                               |
         Store in ChromaDB -----------> Ollama LLM
                                              |
                                              |
                                         Final Answer
                                              |
                                              |
                                       Rich CLI Output
                                              |
                                              |
                                   Phoenix Observability
```

---

## Project Structure

```text
repomind/
│
├── src/
│   └── repomind/
│       ├── chunker/
│       ├── cli/
│       ├── embeddings/
│       ├── git/
│       ├── indexing/
│       ├── llm/
│       ├── models/
│       ├── observability/
│       ├── parser/
│       ├── prompt/
│       ├── rag/
│       ├── reader/
│       ├── retrieval/
│       ├── vectorstore/
│       └── main.py
│
├── repositories/
├── database/
├── pyproject.toml
└── README.md
```

---

## Installation

### Clone the repository

```bash
git clone https://github.com/<your-username>/repomind.git

cd repomind
```

---

### Create Virtual Environment

```bash
python3 -m venv venv
```

Activate it

macOS / Linux

```bash
source venv/bin/activate
```

Windows

```bash
venv\Scripts\activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

or

```bash
pip install typer rich gitpython chromadb pydantic python-dotenv \
    langchain-core langchain-ollama langchain-openai arize-phoenix
```

---

## Install Ollama

Download Ollama

https://ollama.com

Pull the required models

Embedding model

```bash
ollama pull nomic-embed-text
```

Chat model

```bash
ollama pull qwen2.5-coder:7b
```

Verify

```bash
ollama list
```

---

## Run Phoenix (optional)

Tracing is optional. RepoMind works without Phoenix running; spans are simply
dropped.

```bash
pip install "repomind[phoenix]"
```

Start Phoenix in another terminal

```bash
phoenix serve
```

Phoenix UI

```
http://localhost:6006
```

---

## Commands

| Command | What it does |
|---------|--------------|
| `repomind clone <url>` | Clone a repository and index it |
| `repomind ask [repo] [question]` | Ask one question |
| `repomind chat [repo]` | Conversation with follow-ups |
| `repomind pull [repo] [--all]` | Fetch latest commits and re-index |
| `repomind reindex [repo]` | Rebuild an index from disk |
| `repomind list` | Repositories and their index status |
| `repomind info [repo]` | Details about one repository |
| `repomind delete [repo]` | Remove from disk and index |
| `repomind settings` | Interactive settings editor |
| `repomind --version` | Print the version |

Where `[repo]` is optional, omitting it opens a picker.

---

## Running RepoMind

### Clone and Index a Repository

```bash
PYTHONPATH=src python -m repomind.main clone https://github.com/fastapi/typer
```

---

### Configuration

RepoMind runs on Ollama out of the box.

Run `repomind settings` with no arguments to open an arrow-key menu showing
every setting and its current value:

```text
? RepoMind settings (use arrow keys, Enter to select)
 » Answers           ollama / qwen2.5-coder:7b
   Embeddings        ollama / nomic-embed-text
   OpenAI API key    not set
   ───────────────
   Chunks retrieved  15
   Chunking          30 lines, 10 overlap
   Embedding batch   64
   Temperature       0.0
   Phoenix tracing   on
   ───────────────
   Save and exit
   Exit without saving
```

Selecting **Answers** or **Embeddings** asks which provider to use, as another
arrow-key list, then for the model name with the current one pre-filled:

```text
? Which provider should handle answers? (Use arrow keys)
   ollama   (local, no API key)
 » openai   (hosted, needs an API key)

? openai chat model  gpt-4o-mini
```

**OpenAI API key** prompts with hidden input. Invalid values are rejected with
the reason and return you to the menu. Nothing is written to disk until you
choose **Save and exit**, and Esc or Ctrl-C discards everything.

The same settings are scriptable for non-interactive use:

```bash
repomind settings show
repomind settings providers
repomind settings set llm_provider openai
repomind settings set embedding_provider openai
```

The LLM and the embedding model are configured independently, so you can keep
embeddings local and use a hosted model for answers, or the reverse.

Model names are picked from a list too. For Ollama the list is whatever you
have pulled locally, with an option to type any other name:

```text
? Which ollama chat model? (Use arrow keys)
   nomic-embed-text:latest
 » qwen2.5-coder:7b
   Enter a different name...
```

Store an OpenAI key by choosing **OpenAI API key** in the editor, or directly:

```bash
repomind settings set-key --provider openai
```

Input is hidden and the file is written with 600 permissions.

Keys are never written to `config.json` and never printed in full. They are
read from the environment, so `OPENAI_API_KEY` in your shell or in `.env`
works too. Copy `.env.example` to `.env` to get started.

Settings live in `~/.config/repomind/config.json`; any setting can be
overridden for one run with a `REPOMIND_*` environment variable:

```bash
REPOMIND_RETRIEVAL_K=25 repomind ask typer "How do subcommands work?"
```

Each embedding model gets its own Chroma collection, because models produce
vectors of different widths. Switching embedding providers therefore leaves
your existing index intact, but you must re-index to query under the new one:

```bash
repomind settings set embedding_provider openai
repomind reindex typer
```

---

### Update a Repository

Pull the latest commits and refresh the index:

```bash
repomind pull typer
repomind pull --all
repomind pull typer --no-reindex
```

Nothing is re-embedded when the repository is already up to date.

---

### Rebuild an Index

```bash
repomind reindex typer
```

---

### Ask Questions

```bash
repomind ask typer "How do I create a command?"
```

Quotes are optional, so this works too:

```bash
repomind ask typer how do I create a command
```

Omit the repository and RepoMind asks which one:

```bash
repomind ask
```

Answers stream as they are generated. Useful flags:

| Flag | Effect |
|------|--------|
| `--no-stream` | Wait and print the whole answer at once |
| `--show-context` | Print the retrieved chunks before answering |

Example output

```text
Answer

To create a command, define a function using the
@app.command() decorator.

Sources

docs/tutorial/commands/arguments.md

docs_src/tutorial001.py
```

---

### Chat

For follow-up questions, with the conversation kept in context:

```bash
repomind chat typer
```

```text
› how do I create a command?
› and how do I add an option to it?
```

Inside chat:

| Command | Effect |
|---------|--------|
| `/sources` | Show sources for the last answer |
| `/clear` | Forget the conversation so far |
| `/help` | List these commands |
| `/exit` | Leave |

---

### List Repositories

```bash
PYTHONPATH=src python -m repomind.main list
```

Reports what is on disk and how many chunks each repository has indexed, so a
cloned-but-unindexed repository is visible rather than silently appearing
ready.

---

### Repository Information

```bash
PYTHONPATH=src python -m repomind.main info typer
```

---

### Delete Repository

```bash
PYTHONPATH=src python -m repomind.main delete typer
```

---

## RAG Pipeline

```text
User Question
      │
      ▼
Generate Question Embedding
      │
      ▼
Vector Search (ChromaDB)
      │
      ▼
Retrieve Relevant Chunks
      │
      ▼
Prompt Construction
      │
      ▼
Local LLM (Ollama)
      │
      ▼
Generate Answer
      │
      ▼
Display Sources
```

---

## Phoenix Observability

RepoMind integrates with Arize Phoenix for tracing and observability.

Each request records

- Retrieval stage
- Prompt generation
- LLM execution
- Latency
- Repository information
- Retrieved chunk count

This helps debug and evaluate the RAG pipeline.

---

## When Something Goes Wrong

RepoMind turns provider failures into one actionable line rather than a stack
trace:

| Situation | Message |
|-----------|---------|
| Ollama not running | `Ollama is not reachable at http://localhost:11434. Start it with 'ollama serve'` |
| Model not pulled | `Ollama does not have the model 'x'. Pull it with 'ollama pull x'` |
| Bad OpenAI key | `OpenAI rejected your API key. Update it with 'repomind settings'` |
| Quota reached | `OpenAI rate limit or quota reached` |
| Index built with another embedding model | `Re-index it with 'repomind reindex <repo>'` |

Unrecognised errors keep their full traceback, so real bugs stay debuggable.

---

## Data Locations

| What | Where |
|------|-------|
| Settings | `~/.config/repomind/config.json` |
| Secrets | `~/.config/repomind/.env` (permissions 600) |
| Repositories | `<data home>/repositories/` |
| Vector database | `<data home>/database/` |

The data home is `REPOMIND_HOME` if set, otherwise the nearest parent
directory containing both `repositories/` and `database/`, otherwise
`~/.repomind`. This means the installed `repomind` command works from any
directory.

---

## Running Tests

```bash
pytest
```

---

## Supported File Types

- Python
- JavaScript
- TypeScript
- Java
- Go
- Rust
- Markdown
- JSON
- YAML
- TOML

Ignored folders

- `.git`
- `node_modules`
- `venv`
- `__pycache__`
- `dist`
- `build`

---

## Example Workflow

```text
Clone Repository
        │
        ▼
Read Files
        │
        ▼
Parse Documents
        │
        ▼
Chunk Source Code
        │
        ▼
Generate Embeddings
        │
        ▼
Store in ChromaDB
        │
        ▼
Ask Question
        │
        ▼
Semantic Search
        │
        ▼
Retrieve Context
        │
        ▼
Generate Answer
```

---

## Future Improvements

- Function-level chunking
- AST-based parsing
- Hybrid Search (BM25 + Vector Search)
- Streaming responses
- Incremental indexing (only re-embed changed files)
- Multi-repository search
- Conversation memory
- Reranking
- Repository summarization
- Documentation generation

---

## Author

**Sathvik Tati**

Built as a learning project to understand how production-grade Retrieval-Augmented Generation (RAG) systems are designed and implemented using local LLMs.

---

## Contributing

Issues and pull requests are welcome.

```bash
git clone https://github.com/<your-username>/repomind.git
cd repomind
python3 -m venv venv && source venv/bin/activate
pip install -U pip setuptools
pip install -e ".[dev]"
pytest
```

Editable installs need `setuptools>=64`, hence the upgrade step.

Tests use fakes for Ollama, OpenAI and ChromaDB, so the suite runs offline and
needs no API key.

---

## License

MIT. See [LICENSE](LICENSE).
