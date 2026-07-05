# Architecture

This monorepo holds three related tools built while iterating on the same idea:
turn a math paper PDF into structured, interlinked notes (an "Obsidian vault" of
theorems, definitions, proofs, and explanations).

```
                     ┌─────────────────────────┐
                     │   extraction_quality/    │
                     │  benchmark: which OCR/   │
                     │  LLM backend extracts a  │
                     │  PDF's text+math best?   │
                     └─────────────────────────┘
                                  │
                                  │ findings inform which
                                  │ OCR approach to use
                                  ▼
┌───────────────────┐   evolved into   ┌───────────────────┐
│  pdf_atomization/  │ ───────────────▶ │     pipeline/      │
│  1st-gen prototype │                  │  2nd-gen, unified  │
│  (input: pre-OCR'd │                  │  (input: raw PDF)  │
│  markdown)         │                  └───────────────────┘
└───────────────────┘
```

## Evolution

1. **`extraction_quality/`** answers "which extraction backend should we trust?"
   by running the same PDF through 8 different OCR/LLM backends (Claude, GPT-4o,
   Gemini vision, nougat, marker, pymupdf, tesseract, mathpix) and saving each
   result for manual comparison.
2. **`pdf_atomization/`** was the first attempt at the atomization idea: given an
   already-OCR'd markdown file, regex-extract "atoms" (theorems, definitions,
   propositions, etc.), let a human review which ones to keep, then use Gemini to
   generate a slug, clean statement, proof, and explanations for each — writing
   the result as an Obsidian-style note tree.
3. **`pipeline/`** is the mature, unified version: it folds OCR into the same
   pipeline (chunked PDF → Gemini Files API), adds a RAG step (paragraph
   embeddings + cosine similarity) so distant cross-references can be retrieved
   as context, and produces the same atom/proof/explanation output as
   `pdf_atomization/` but starting directly from a raw PDF.

## Shared concerns

All three read secrets from a single root-level `.env` (see the root
[README](../README.md#environment-variables)) and share one `uv` workspace
(single lockfile, single `.venv`, see the root `pyproject.toml`). Each still has
its own non-secret `config.toml` for model choice, chunk size, DPI, etc.
