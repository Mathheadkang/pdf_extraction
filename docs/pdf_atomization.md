# `pdf_atomization/`

The first-generation prototype of the atomization idea. Unlike `pipeline/`, it
takes **already-OCR'd Markdown** as input (not a raw PDF) — you run OCR
separately first, then point this at the resulting `.md` file.

## Flow (`atomize.py`)

1. **Regex atom extraction** (`parse_atoms`) — finds `**THEOREM 2.11.**`-style
   headers for THEOREM, PROPOSITION, DEFINITION, EXAMPLE (main atoms) and LEMMA,
   COROLLARY, REMARK, CLAIM (sub-assets), attaching each sub-asset to the nearest
   preceding main atom (`assign_subassets`).
2. **Interactive review loop** — accept/skip/edit-name/quit/resume-all over the
   terminal; this step requires a human at a terminal and is not scriptable
   (there is no `--no-review` flag here, unlike `pipeline/`).
3. **Per-atom LLM calls** via Gemini (`google-genai`, the same SDK `pipeline/`
   uses): one call to generate a slug + clean statement, one batched call to
   find cross-atom dependencies, one call per atom for proof + two explanations
   + sub-asset content.
4. **Interlinks pass** — resolves dependency references into wiki-style relative
   links between the generated notes.
5. **`structure.md`** — top-level abstract + Mermaid dependency graph + section
   listing.

Output is written to `output/<slug>/` (index.md, proof/, explanation/), state is
persisted to `output/.state.json` for resumability — mirroring `pipeline/`'s
output shape.

## Running it

```bash
cd pdf_atomization
uv run python atomize.py    # interactive; requires terminal input for review
```

The input file is configured via `config.toml`'s `[paper].filename`, resolved
relative to `pdf_atomization/data/`.

## Configuration

- `config.toml` — `[gemini].model`, `[paper].filename` (non-secret).
- `.env` (repo root) — `GEMINI_API_KEY` (secret).

## Relationship to `pipeline/`

`pipeline/` is the direct successor to this project: same atom/proof/explanation
generation approach, but it folds OCR into the pipeline (raw PDF in, not
pre-OCR'd markdown) and adds a RAG retrieval step for cross-referencing distant
content. See [architecture.md](architecture.md) for how the three sub-projects
relate.
