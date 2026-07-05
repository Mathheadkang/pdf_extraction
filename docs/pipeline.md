# `pipeline/`

The most mature sub-project: takes a raw math-paper PDF and produces a folder of
interlinked, Obsidian-style Markdown notes — one per theorem/definition/etc.
("atom"), each with a cleaned statement, proof, two independent explanations,
and links to its dependencies.

## Phases (see `pipeline.py` module docstring)

1. **Chunked OCR** — the PDF is split into `config.CHUNK_SIZE`-page chunks (default
   10), each uploaded to the Gemini Files API and OCR'd. JSTOR-style watermark
   lines are stripped (`_strip_watermarks`); chunks that look truncated
   (`_chunk_is_truncated`) are retried.
2. **Atom extraction** — regex over the full OCR'd corpus finds `**THEOREM 2.11.**`
   / `THEOREM 2.11.`-style headers for THEOREM, PROPOSITION, DEFINITION, EXAMPLE,
   LEMMA, COROLLARY, REMARK, CLAIM (`parse_atoms`). Duplicates (bold vs. plain form
   of the same number) are merged, first occurrence wins.
3. **RAG index** — the corpus is chunked into ~300-word paragraphs
   (`split_into_paragraphs`) and embedded via `models/gemini-embedding-001`,
   cached to `output/.embedding_cache.npz`. Retrieval is plain cosine similarity
   top-K (`cosine_top_k`), used later to pull in relevant but distant context per
   atom.
4. **Interactive review** — accept/skip/edit-name/quit/resume-all loop over the
   extracted atoms (skippable with `--no-review` for a fully scriptable run).
5. **Dependency finding** — one batched LLM call finds cross-references between
   atoms; hallucinated references that don't match a real atom are dropped.
6. **Per-atom generation** — slug + structured statement (using both local
   preceding context and RAG-retrieved distant context), then proof + two
   explanations + any sub-assets, each written to `output/<slug>/`.
7. **Interlinks pass** — dependency atom numbers are resolved into wiki-style
   relative links between notes.
8. **`structure.md`** — a top-level abstract + Mermaid dependency graph + section
   listing for the whole output, meant to be opened as the vault's index.

State is persisted incrementally to `output/.state.json` so a run can be resumed.

## Running it

```bash
cd pipeline
uv run python pipeline.py paper.pdf              # interactive review
uv run python pipeline.py paper.pdf --no-review  # auto-accept all atoms
```

Output lands in `pipeline/output/` (gitignored — treat it as generated data, not
source).

## Configuration

- `config.toml` — `[gemini].model` (non-secret).
- `.env` (repo root) — `GEMINI_API_KEY` (secret, see root README).
- `config.py` also exposes `CHUNK_SIZE`, `EMBED_MODEL`, `TOP_K`, `API_DELAY` as
  plain module constants if you need to tune retrieval/rate limiting.
