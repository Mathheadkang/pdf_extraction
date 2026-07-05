# `extraction_quality/`

A benchmark harness for comparing PDF text/math extraction backends against the
same input PDF, so you can decide which one to trust before building a pipeline
on top of it.

## Backends (`models/`)

| Key         | Type          | Notes                                                    |
|-------------|---------------|-----------------------------------------------------------|
| `claude`    | LLM vision    | Renders pages to images, asks Claude to transcribe        |
| `openai`    | LLM vision    | Same, via GPT-4o                                           |
| `gemini`    | LLM vision    | Uploads PDF chunks directly via the Gemini Files API       |
| `nougat`    | Local model   | `nougat-ocr`; optional extra, installs heavy ML deps       |
| `marker`    | Local model   | `marker-pdf`; optional extra, installs heavy ML deps       |
| `pymupdf`   | Local, no OCR | `pymupdf4llm` text-layer extraction; no API key needed     |
| `tesseract` | Local OCR     | Needs `brew install tesseract` (or equivalent) separately  |
| `mathpix`   | Hosted OCR API| Needs a Mathpix account (`MATHPIX_APP_ID`/`MATHPIX_APP_KEY`)|

`router.py`'s `_REGISTRY` dict maps each key to its extractor class; `Router`
loads `config.toml`, injects secrets from the root `.env` (see below), and
dispatches to one backend (or `"all"`).

## Running it

```bash
cd extraction_quality
python main.py pdf_data/paper.pdf                    # uses config.toml's [model].active
python main.py pdf_data/paper.pdf --model claude      # override
python main.py pdf_data/paper.pdf --model all         # run every registered backend
python main.py pdf_data/paper.pdf --config other.toml # point at a different config
```

Output markdown files are written to `output/`, one per `{pdf_stem}_{model}_{timestamp}.md`.

## Optional heavy extras

`nougat` and `marker` pull in `torch`-based dependencies and are not installed by
a plain `uv sync`. Install them explicitly when you need them:

```bash
uv sync --extra nougat
uv sync --extra marker
uv sync --extra all       # everything, including tesseract's pip deps
```
(Tesseract itself, and Mathpix's account setup, are external prerequisites —
see the docstrings in `models/ocr/tesseract_model.py` and `mathpix_model.py`.)

## Configuration

- `config.toml` — `[model].active`, per-backend `model`/`max_tokens`/`dpi`/etc.
  (non-secret settings only).
- `.env` (repo root) — `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`,
  `MATHPIX_APP_ID`, `MATHPIX_APP_KEY`. `Router.__init__` reads these and injects
  them into the in-memory config dict — the extractor classes themselves never
  read `config.toml`'s secrets directly (there are none left to read).
