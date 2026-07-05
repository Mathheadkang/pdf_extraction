# pdf_extraction

A monorepo of three related research tools for extracting structured
mathematical content from PDFs and turning it into interlinked, Obsidian-style
notes (theorems, definitions, proofs, explanations) using LLM-based OCR and
Gemini. See [docs/architecture.md](docs/architecture.md) for how the three
sub-projects relate.

## Sub-projects

| Directory              | What it does                                                                 | Docs |
|-------------------------|-------------------------------------------------------------------------------|------|
| `pipeline/`              | Most mature: raw PDF → chunked OCR → atoms → RAG retrieval → review → proofs → Obsidian notes | [docs/pipeline.md](docs/pipeline.md) |
| `extraction_quality/`    | Benchmark harness comparing 8 OCR/LLM extraction backends on the same PDF     | [docs/extraction_quality.md](docs/extraction_quality.md) |
| `pdf_atomization/`       | Earlier prototype of the same atomization/proof flow, starting from pre-OCR'd markdown instead of a raw PDF | [docs/pdf_atomization.md](docs/pdf_atomization.md) |

## Setup

This repo is a single [uv](https://docs.astral.sh/uv/) workspace — one lockfile
and one virtual environment cover all three sub-projects.

```bash
# 1. Install uv: https://docs.astral.sh/uv/getting-started/installation/

# 2. Clone and enter the repo
git clone <this-repo>
cd pdf_extraction

# 3. Set up your secrets
cp .env.example .env
# then edit .env and fill in real API keys

# 4. Install base dependencies for all three sub-projects into one .venv
uv sync

# 5. (extraction_quality only) optionally install heavy OCR backends
uv sync --extra nougat   # or --extra marker / --extra all
```

## Environment variables

All secrets live in a single root-level `.env` (gitignored — never commit it).
Non-secret settings (model names, DPI, chunk size, etc.) stay in each
sub-project's own `config.toml`.

| Variable            | Used by                                    | Where to get it |
|---------------------|---------------------------------------------|------------------|
| `GEMINI_API_KEY`     | `pipeline/`, `pdf_atomization/`, `extraction_quality`'s gemini model | [Google AI Studio](https://aistudio.google.com/) |
| `ANTHROPIC_API_KEY`  | `extraction_quality`'s claude model          | [console.anthropic.com](https://console.anthropic.com/) |
| `OPENAI_API_KEY`     | `extraction_quality`'s openai/gpt-4o model    | [platform.openai.com](https://platform.openai.com/) |
| `MATHPIX_APP_ID` / `MATHPIX_APP_KEY` | `extraction_quality`'s mathpix model | [mathpix.com](https://mathpix.com/) |

## Running each sub-project

```bash
# pipeline: raw PDF -> Obsidian vault
cd pipeline && uv run python pipeline.py paper.pdf [--no-review]

# extraction_quality: benchmark one PDF across extraction backends
cd extraction_quality && uv run python main.py pdf_data/paper.pdf --model gemini

# pdf_atomization: pre-OCR'd markdown -> Obsidian vault (interactive)
cd pdf_atomization && uv run python atomize.py
```

## Running tests

```bash
uv run pytest
```

Tests cover pure-logic functions (atom parsing, RAG retrieval math, config/env
loading, secret injection) and don't require real API keys or network access —
safe to run with or without a populated `.env`.

## Docs

See [docs/](docs/) for per-sub-project architecture and usage details, and
[docs/architecture.md](docs/architecture.md) for how the three pieces relate.

## Status

Research code — these are evolving prototypes, not a stable released tool.
Expect rough edges, especially in `pdf_atomization/` (the earliest of the three).
