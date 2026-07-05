#!/usr/bin/env python3
"""
pipeline.py — Unified PDF → Atom Pipeline

Usage:
    uv run python pipeline.py paper.pdf [--no-review]

Phases:
  1. Chunked OCR (10 pages per Gemini Files API call)
  2. Regex atom extraction from full corpus
  2.5. Build paragraph embedding index for RAG (Gemini embedding-001)
  3. Interactive review loop (accept/skip/edit/quit/resume-all)
  4. Batch dependency finding (1 LLM call for all atoms)
  5. Per-atom: slug+structured statement (1 call) + RAG retrieval + proof+explanations (1 call)
  6. Interlinks pass (resolve atom numbers → slugs)
  7. structure.md generation

index.md structure per atom:
  Input / Statement / Key Ideas / References / Dependencies / Sub-assets / Proofs & Explanations
"""

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from google import genai
from google.genai import types

import config

# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------

_client = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            print("ERROR: GEMINI_API_KEY not set. Add it to config.toml or set env var.")
            sys.exit(1)
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def call_llm(prompt: str, model: str | None = None) -> str:
    """Call Gemini and return response text. Takes a plain string."""
    client = get_client()
    time.sleep(config.API_DELAY)
    response = client.models.generate_content(
        model=model or config.GEMINI_MODEL,
        contents=[prompt],
    )
    return response.text.strip()


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def load_prompt(name: str) -> str:
    path = config.PROMPTS_DIR / f"{name}.txt"
    return path.read_text()


def render_prompt(template: str, **kwargs) -> str:
    r"""Replace {key} placeholders; leaves LaTeX braces (e.g. \mathbb{R}) untouched."""
    for key, value in kwargs.items():
        template = template.replace("{" + key + "}", str(value))
    return template


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def load_state() -> dict:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if config.STATE_FILE.exists():
        return json.loads(config.STATE_FILE.read_text())
    return {
        "chunks_processed": [],
        "chunk_data": [],
        "atoms": [],
        "accepted_atoms": [],
        "slug_map": {},
        "processed": [],
        "dependencies": {},
        "embedding_built": False,
    }


def save_state(state: dict):
    config.STATE_FILE.write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# Atom type constants
# ---------------------------------------------------------------------------

ATOM_TYPES = ["THEOREM", "PROPOSITION", "DEFINITION", "EXAMPLE",
              "LEMMA", "COROLLARY", "REMARK", "CLAIM"]
MAIN_ATOM_TYPES = {"THEOREM", "PROPOSITION", "DEFINITION", "EXAMPLE"}
SUB_ASSET_TYPES = {"LEMMA", "COROLLARY", "REMARK", "CLAIM"}

# Matches **THEOREM 2.11.** or **Theorem 2.11** (bold format, trailing dot+stars optional)
_ATOM_BOLD_RE = re.compile(
    r'^\*\*(' + '|'.join(ATOM_TYPES) + r')\s+(\d+\.\d+(?:\.\d+)*)\.?\*\*',
    re.MULTILINE | re.IGNORECASE,
)
# Matches "Example 7.3." or "Theorem 7.3" at start of a line (non-bold, requires X.Y format)
_ATOM_PLAIN_RE = re.compile(
    r'^(' + '|'.join(ATOM_TYPES) + r')\s+(\d+\.\d+(?:\.\d+)*)[\.\s]',
    re.MULTILINE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_json_object(text: str):
    """Extract first valid JSON object or array using raw_decode (handles LaTeX braces)."""
    text = re.sub(r'```(?:json)?\s*', '', text)
    text = re.sub(r'```', '', text)
    decoder = json.JSONDecoder()
    for start_char in ('{', '['):
        idx = 0
        while True:
            pos = text.find(start_char, idx)
            if pos == -1:
                break
            try:
                obj, _ = decoder.raw_decode(text, pos)
                return obj
            except json.JSONDecodeError:
                idx = pos + 1
    return None


def _subasset_filename(sa: dict) -> str:
    """Generate filename for a sub-asset file."""
    num_safe = sa["number"].replace(".", "-")
    return f"{sa['type'].lower()}-{num_safe}.md"


# ---------------------------------------------------------------------------
# RAG: embedding index + retrieval
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts. Returns shape (N, D) float32 array."""
    client = get_client()
    time.sleep(config.API_DELAY)
    result = client.models.embed_content(
        model=config.EMBED_MODEL,
        contents=texts,
    )
    return np.array([e.values for e in result.embeddings], dtype=np.float32)


def embed_single(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def split_into_paragraphs(text: str, max_words: int = 300) -> list[str]:
    """Split corpus into ~300-word paragraphs on blank lines."""
    raw_paras = re.split(r'\n{2,}', text)
    paragraphs: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in raw_paras:
        para = para.strip()
        if not para:
            continue
        para_len = len(para.split())
        in_latex = para.startswith('$$') or para.startswith('\\begin')
        if current_len + para_len > max_words and current and not in_latex:
            paragraphs.append('\n\n'.join(current))
            current = [para]
            current_len = para_len
        else:
            current.append(para)
            current_len += para_len
    if current:
        paragraphs.append('\n\n'.join(current))
    return [p for p in paragraphs if len(p.strip()) > 20]


def build_embedding_index(corpus: str, state: dict) -> tuple[np.ndarray, list[str]]:
    """Build (or load cached) paragraph embedding index."""
    print(f"\n--- Phase 2.5: Building Embedding Index ---")
    if config.EMBEDDING_CACHE.exists() and state.get("embedding_built"):
        print("  Loading cached embedding index...")
        data = np.load(str(config.EMBEDDING_CACHE), allow_pickle=True)
        matrix = data["matrix"]
        paragraphs = list(data["paragraphs"])
        print(f"  Loaded {len(paragraphs)} paragraphs, shape {matrix.shape}")
        return matrix, paragraphs

    paragraphs = split_into_paragraphs(corpus)
    print(f"  Split into {len(paragraphs)} paragraphs")

    batch_size = 100
    all_embeddings: list[np.ndarray] = []
    for i in range(0, len(paragraphs), batch_size):
        batch = paragraphs[i:i + batch_size]
        print(f"  Embedding batch {i // batch_size + 1} ({len(batch)} paras)...")
        all_embeddings.append(embed_texts(batch))

    matrix = np.vstack(all_embeddings).astype(np.float32)
    np.savez(str(config.EMBEDDING_CACHE),
             matrix=matrix,
             paragraphs=np.array(paragraphs, dtype=object))
    state["embedding_built"] = True
    save_state(state)
    print(f"  Saved embedding cache ({matrix.shape}).")
    return matrix, paragraphs


def cosine_top_k(query_emb: np.ndarray, matrix: np.ndarray, k: int = 7) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_emb)
    norms = np.where(norms == 0, 1e-8, norms)
    sims = (matrix @ query_emb) / norms
    return np.argsort(sims)[::-1][:k]


def retrieve_context(atom: dict, matrix: np.ndarray, paragraphs: list[str]) -> str:
    """Retrieve top-K relevant paragraphs for an atom via cosine similarity."""
    query = atom.get("raw_content", "")[:600]
    query_emb = embed_single(query)
    top_idx = cosine_top_k(query_emb, matrix, k=config.TOP_K)
    retrieved = [paragraphs[i] for i in top_idx]
    return "\n\n---\n\n".join(retrieved)


# ---------------------------------------------------------------------------
# Phase 1: Chunked OCR (no atom extraction)
# ---------------------------------------------------------------------------

def split_pdf_to_chunks(pdf_path: str, chunk_size: int = 10) -> list[tuple[int, int, str]]:
    """Split PDF into chunk_size-page temp files.

    Returns list of (start_page, end_page_inclusive, tmp_path).
    """
    doc = fitz.open(pdf_path)
    total = len(doc)
    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total) - 1
        chunk_doc = fitz.open()
        chunk_doc.insert_pdf(doc, from_page=start, to_page=end)
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        chunk_doc.save(tmp.name)
        chunk_doc.close()
        tmp.close()
        chunks.append((start, end, tmp.name))
    doc.close()
    return chunks


# Patterns that indicate the OCR was cut short by a watermark/footer
_TRUNCATION_PATTERNS = [
    re.compile(r'This content downloaded from', re.IGNORECASE),
    re.compile(r'All use subject to https?://', re.IGNORECASE),
    re.compile(r'jstor\.org/terms', re.IGNORECASE),
]
# Minimum chars per page; chunks below this are considered failed OCR
# Good chunks average ~1900 chars/page; bad (truncated) chunks are ~200-300 chars/page
_MIN_CHARS_PER_PAGE = 800


def _strip_watermarks(text: str) -> str:
    """Remove JSTOR-style download watermark lines from OCR output."""
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        if any(p.search(line) for p in _TRUNCATION_PATTERNS):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _chunk_is_truncated(text: str, num_pages: int) -> bool:
    """Return True if the OCR text looks truncated (too short or ends with watermark)."""
    if len(text) < _MIN_CHARS_PER_PAGE * num_pages:
        return True
    # Check if the last 300 chars contain a truncation pattern
    tail = text[-300:]
    return any(p.search(tail) for p in _TRUNCATION_PATTERNS)


def ocr_chunk(chunk_path: str, start_page: int, end_page: int, ocr_prompt: str) -> str:
    """Upload a PDF chunk to Gemini Files API and return OCR text."""
    client = get_client()
    print(f"    Uploading pages {start_page + 1}–{end_page + 1}...")
    with open(chunk_path, "rb") as f:
        uploaded = client.files.upload(
            file=f,
            config=types.UploadFileConfig(
                mime_type="application/pdf",
                display_name=f"chunk_{start_page}_{end_page}.pdf",
            ),
        )

    try:
        print(f"    OCR call for pages {start_page + 1}–{end_page + 1}...")
        time.sleep(config.API_DELAY)
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[uploaded, ocr_prompt],
            config=types.GenerateContentConfig(max_output_tokens=65536),
        )
        ocr_text = _strip_watermarks(response.text.strip())
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass

    print(f"    OCR result: {len(ocr_text):,} chars")
    return ocr_text


def run_phase1(pdf_path: str, state: dict) -> str:
    """Phase 1: OCR all PDF chunks. Returns full_corpus string."""
    ocr_prompt = load_prompt("ocr_extract")

    print(f"\n--- Phase 1: Chunked OCR ---")
    chunks = split_pdf_to_chunks(pdf_path, config.CHUNK_SIZE)
    print(f"  PDF split into {len(chunks)} chunk(s) of up to {config.CHUNK_SIZE} pages")

    processed_keys = set(state.get("chunks_processed", []))
    chunk_data_by_key = {c["chunk_key"]: c for c in state.get("chunk_data", [])}

    # Invalidate any previously cached chunks that look truncated
    for chunk_key, cdata in list(chunk_data_by_key.items()):
        cached_text = cdata.get("ocr_text", "")
        start_p, end_p = (int(x) for x in chunk_key.split("-"))
        num_pages = end_p - start_p + 1
        if _chunk_is_truncated(cached_text, num_pages):
            print(f"    [invalidate] Chunk {chunk_key} looks truncated "
                  f"({len(cached_text):,} chars for {num_pages} pages) — will re-OCR")
            del chunk_data_by_key[chunk_key]
            if chunk_key in processed_keys:
                processed_keys.discard(chunk_key)
            state["chunks_processed"] = list(processed_keys)
            state["chunk_data"] = list(chunk_data_by_key.values())
            save_state(state)

    for start, end, tmp_path in chunks:
        chunk_key = f"{start}-{end}"
        try:
            if chunk_key in processed_keys:
                print(f"    [cached] pages {start + 1}–{end + 1} "
                      f"({len(chunk_data_by_key[chunk_key].get('ocr_text','')): ,} chars)")
                continue

            ocr_text = ocr_chunk(tmp_path, start, end, ocr_prompt)
            num_pages = end - start + 1
            if _chunk_is_truncated(ocr_text, num_pages):
                print(f"    [warn] Chunk {chunk_key} still looks truncated after OCR "
                      f"({len(ocr_text):,} chars for {num_pages} pages)")

            chunk_data_by_key[chunk_key] = {
                "chunk_key": chunk_key,
                "ocr_text": ocr_text,
            }
            state["chunk_data"] = list(chunk_data_by_key.values())
            processed_keys.add(chunk_key)
            state["chunks_processed"] = list(processed_keys)
            save_state(state)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # Join corpus in page order
    def chunk_sort_key(c):
        return int(c["chunk_key"].split("-")[0])

    sorted_chunks = sorted(chunk_data_by_key.values(), key=chunk_sort_key)
    full_corpus = "\n\n".join(c.get("ocr_text", "") for c in sorted_chunks)
    print(f"  Corpus: {len(full_corpus):,} chars from {len(sorted_chunks)} chunk(s)")

    return full_corpus


# ---------------------------------------------------------------------------
# Phase 2: Regex atom extraction from full corpus
# ---------------------------------------------------------------------------

def parse_atoms(corpus: str) -> list[dict]:
    """Phase 2: Extract all atoms from corpus via regex.

    Uses two patterns: bold (**THEOREM X.Y.**) and plain (THEOREM X.Y.) at line start.
    Bold takes priority; plain matches only used for numbers not found by bold regex.
    Deduplicates by number (first occurrence wins).
    """
    bold_matches = list(_ATOM_BOLD_RE.finditer(corpus))
    bold_nums = {m.group(2) for m in bold_matches}
    plain_matches = [m for m in _ATOM_PLAIN_RE.finditer(corpus) if m.group(2) not in bold_nums]

    # Merge and sort by position in text
    all_matches = sorted(bold_matches + plain_matches, key=lambda m: m.start())

    # Deduplicate: keep first occurrence of each number
    seen: set[str] = set()
    matches = []
    for m in all_matches:
        num = m.group(2)
        if num not in seen:
            seen.add(num)
            matches.append(m)

    atoms = []
    for idx, m in enumerate(matches):
        atom_type = m.group(1).upper()
        number = m.group(2)
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(corpus)
        raw_content = corpus[m.start():content_end].strip()

        # Capture up to 2000 chars immediately before this atom for local context
        pre_start = max(0, m.start() - 2000)
        preceding_context = corpus[pre_start:m.start()].strip()

        atoms.append({
            "type": atom_type,
            "number": number,
            "raw_content": raw_content,
            "preceding_context": preceding_context,
            "slug": None,
            "parent": None,
        })

    return atoms


def assign_subassets(atoms: list[dict]) -> list[dict]:
    """Attach sub-assets (LEMMA/REMARK/COROLLARY/CLAIM) to the nearest preceding main atom."""
    last_main_num = None
    for atom in atoms:
        if atom.get("type", "").upper() in MAIN_ATOM_TYPES:
            last_main_num = atom.get("number")
        elif atom.get("type", "").upper() in SUB_ASSET_TYPES:
            if last_main_num is not None:
                atom["parent"] = last_main_num
    return atoms


# ---------------------------------------------------------------------------
# Phase 3: Interactive review loop
# ---------------------------------------------------------------------------

def review_loop(atoms: list[dict], state: dict) -> list[dict]:
    """Let user accept/skip/edit each main atom. Returns list of accepted atom records."""
    accepted_numbers = {a["number"] for a in state.get("accepted_atoms", [])}
    main_atoms = [a for a in atoms if a["type"] in MAIN_ATOM_TYPES]

    print(f"\n{'='*60}")
    print(f"Found {len(main_atoms)} main atoms to review.")
    print(f"Commands: [a]ccept  [s]kip  [e]dit-name  [q]uit  [r]esume-all")
    print(f"{'='*60}\n")

    for atom in main_atoms:
        if atom["number"] in accepted_numbers:
            print(f"  [already accepted] {atom['type']} {atom['number']}")
            continue

        # Show preview
        preview_lines = atom["raw_content"].split('\n')[:7]
        print(f"\n--- {atom['type']} {atom['number']} ---")
        for ln in preview_lines:
            print(f"  {ln[:100]}")
        print()

        while True:
            choice = input("  [a/s/e/q/r]? ").strip().lower()
            if choice == 'a':
                state["accepted_atoms"].append({
                    "number": atom["number"],
                    "type": atom["type"],
                    "custom_name": None,
                })
                save_state(state)
                print(f"  Accepted.")
                break
            elif choice == 's':
                print(f"  Skipped.")
                break
            elif choice == 'e':
                name = input("  Enter custom slug name: ").strip()
                state["accepted_atoms"].append({
                    "number": atom["number"],
                    "type": atom["type"],
                    "custom_name": name,
                })
                save_state(state)
                print(f"  Accepted with name: {name}")
                break
            elif choice == 'q':
                print("  Quitting review. Run again to continue.")
                save_state(state)
                return state["accepted_atoms"]
            elif choice == 'r':
                # Accept all remaining
                remaining = main_atoms[main_atoms.index(atom):]
                accepted_set = {x["number"] for x in state["accepted_atoms"]}
                for a in remaining:
                    if a["number"] not in accepted_set:
                        state["accepted_atoms"].append({
                            "number": a["number"],
                            "type": a["type"],
                            "custom_name": None,
                        })
                        accepted_set.add(a["number"])
                save_state(state)
                print(f"  Accepted all remaining ({len(remaining)} atoms).")
                return state["accepted_atoms"]
            else:
                print("  Unknown command.")

    return state["accepted_atoms"]


# ---------------------------------------------------------------------------
# Phase 4: Batch dependency finding
# ---------------------------------------------------------------------------

def find_all_dependencies_batch(atoms: list[dict]) -> dict[str, list[str]]:
    """Single LLM call to find all atom dependencies at once."""
    find_deps_template = load_prompt("find_all_dependencies")
    atom_list = [
        {"type": a["type"], "number": a["number"], "preview": a["raw_content"][:300]}
        for a in atoms
    ]
    prompt = render_prompt(find_deps_template,
        atom_list_json=json.dumps(atom_list, indent=2),
    )
    raw = call_llm(prompt)
    try:
        result = extract_json_object(raw)
        if isinstance(result, dict):
            return result
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# Phase 5: Per-atom LLM calls
# ---------------------------------------------------------------------------

def _parse_block(raw: str, marker: str) -> str:
    """Extract multi-line content following a MARKER: line, up to the next ALL-CAPS marker."""
    pattern = re.compile(
        r'^' + re.escape(marker) + r':\s*\n(.*?)(?=\n[A-Z][A-Z _]+:\s*\n|\Z)',
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    m = pattern.search(raw)
    return m.group(1).strip() if m else ""


def generate_slug_and_statement(
    atom: dict, state: dict,
    emb_matrix: "np.ndarray | None" = None,
    emb_paragraphs: "list[str] | None" = None,
) -> tuple[str, str, dict]:
    """1 LLM call: slug + structured fields (input, statement, key_ideas, references).

    Uses both preceding_context (local) and RAG retrieval (distant) as context.
    Returns (slug, statement, extras) where extras = {input, key_ideas, references}.
    """
    # RAG retrieval for distant context
    enriched_context = "(none)"
    if emb_matrix is not None and emb_paragraphs is not None:
        enriched_context = retrieve_context(atom, emb_matrix, emb_paragraphs)

    template = load_prompt("slug_and_statement")
    prompt = render_prompt(template,
        atom_type=atom["type"],
        atom_number=atom["number"],
        raw_content=atom["raw_content"],
        preceding_context=atom.get("preceding_context", "(none)"),
        enriched_context=enriched_context,
    )
    raw = call_llm(prompt)

    # SLUG (single line)
    raw_slug = "atom"
    slug_m = re.search(r'^SLUG:\s*(.+)$', raw, re.MULTILINE | re.IGNORECASE)
    if slug_m:
        raw_slug = slug_m.group(1).strip()

    # Multi-line blocks
    atom_input = _parse_block(raw, "INPUT")
    statement  = _parse_block(raw, "STATEMENT") or atom["raw_content"]
    key_ideas  = _parse_block(raw, "KEY IDEAS")
    references = _parse_block(raw, "REFERENCES")

    # Fallbacks: ensure no field is empty
    if not atom_input or atom_input.lower() in ("none", "none."):
        atom_input = f"As defined in the context of {atom['type'].lower()} {atom['number']}."
    if not key_ideas or key_ideas.lower().strip().lstrip("- ") in ("none", ""):
        key_ideas = f"- Core result of {atom['type'].lower()} {atom['number']}"
    if not references or references.lower() in ("none", "none."):
        references = "Standalone result"

    # Custom name from review overrides LLM slug
    accepted = next((a for a in state.get("accepted_atoms", []) if a["number"] == atom["number"]), None)
    if accepted and accepted.get("custom_name"):
        raw_slug = accepted["custom_name"]

    slug = re.sub(r'[^a-z0-9-]', '-', raw_slug.lower().strip())
    slug = re.sub(r'-+', '-', slug).strip('-') or "atom"
    full_slug = f"{atom['number'].replace('.', '-')}-{slug}"

    extras = {
        "input": atom_input,
        "key_ideas": key_ideas,
        "references": references,
    }
    return full_slug, statement, extras


def find_subassets_for_atom(atom: dict, all_atoms: list[dict]) -> list[dict]:
    """Get sub-assets assigned to this atom."""
    return [a for a in all_atoms if a.get("parent") == atom.get("number")]


def parse_content_bundle(text: str, subassets: list[dict]) -> tuple[str, list[str], dict[str, str]]:
    """Parse structured output from proof_explanations_subassets prompt."""
    parts = re.split(r'^(## .+)$', text, flags=re.MULTILINE)
    sections: dict[str, str] = {}
    current_key: str | None = None
    for part in parts:
        if part.startswith('## '):
            current_key = part[3:].strip()
            sections[current_key] = ''  # type: ignore[index]
        elif current_key is not None:
            sections[current_key] = part.strip()

    proof = sections.get('Proof', '')

    explanations: list[str] = []
    for i in range(1, 20):
        key = f'Explanation {i}'
        if key in sections:
            explanations.append(f'## Explanation {i}\n\n{sections[key]}')
        else:
            break

    subasset_proofs: dict[str, str] = {}
    for sa in subassets:
        key = f'Sub-asset: {sa["type"]} {sa["number"]}'
        if key in sections:
            subasset_proofs[sa['number']] = sections[key]

    return proof, explanations, subasset_proofs


def generate_content_bundle(atom: dict, subassets: list[dict],
                             statement: str,
                             enriched_context: str = "") -> tuple[str, list[str], dict[str, str]]:
    """Single LLM call: proof + explanations + all sub-asset content.

    enriched_context: top-K relevant corpus passages retrieved via RAG.
    """
    template = load_prompt("proof_explanations_subassets")
    subassets_text = "\n".join(
        f"- {a['type']} {a['number']}: {a['raw_content'][:300]}"
        for a in subassets
    ) or "(none)"

    prompt = render_prompt(template,
        atom_type=atom["type"],
        atom_number=atom["number"],
        statement=statement,
        subassets=subassets_text,
        enriched_context=enriched_context or "(none)",
        raw_proof=atom["raw_content"],
    )
    raw = call_llm(prompt)
    return parse_content_bundle(raw, subassets)


# ---------------------------------------------------------------------------
# Write atom files
# ---------------------------------------------------------------------------

def write_atom_files(atom: dict, slug: str, statement: str, proof_content: str,
                     subassets: list[dict], explanations: list[str],
                     dependencies: list[str], state: dict, subasset_proofs: dict,
                     extras: dict | None = None):
    """Write index.md, proof/proof.md, explanation files, and sub-asset files."""
    atom_dir = config.OUTPUT_DIR / slug
    proof_dir = atom_dir / "proof"
    explanation_dir = atom_dir / "explanation"

    atom_dir.mkdir(parents=True, exist_ok=True)
    proof_dir.mkdir(exist_ok=True)
    explanation_dir.mkdir(exist_ok=True)

    atom_type = atom.get("type", "")
    atom_number = atom.get("number", "")
    slug_map = state.get("slug_map", {})
    extras = extras or {}

    # -- index.md (structured, no proof content here) --
    # Format mirrors: Theorem / Input / Statement / Key Ideas / References / Dependencies / Links
    atom_input = extras.get("input", "").strip() or f"See {atom_type.lower()} {atom_number} context."
    key_ideas  = extras.get("key_ideas", "").strip() or f"- Core result of {atom_type.lower()} {atom_number}"
    references = extras.get("references", "").strip() or "Standalone result"

    lines = [f"# {atom_type} {atom_number}", ""]

    lines += ["## Input", "", atom_input, ""]
    lines += ["## Statement", "", statement, ""]
    lines += ["## Key Ideas", "", key_ideas, ""]
    lines += ["## References", "", references, ""]

    # Dependencies
    if dependencies:
        dep_lines = []
        for dep_num in dependencies:
            dep_slug = slug_map.get(dep_num, dep_num)
            dep_lines.append(f"- [{dep_num}](../{dep_slug}/index.md)")
        lines += ["## Dependencies", ""] + dep_lines + [""]

    # Sub-assets
    if subassets:
        sa_lines = [
            f"- [{sa['type']} {sa['number']}](proof/{_subasset_filename(sa)})"
            for sa in subassets
        ]
        lines += ["## Sub-assets", ""] + sa_lines + [""]

    # Links to proof and explanations (proof content is in proof/proof.md, not here)
    expl_links = [f"- [Explanation {i}](explanation/explanation{i}.md)"
                  for i in range(1, len(explanations) + 1)] \
                 or ["- [Explanation 1](explanation/explanation1.md)"]
    lines += ["## Proofs & Explanations", "- [Proof](proof/proof.md)"] + expl_links + [""]

    (atom_dir / "index.md").write_text("\n".join(lines))

    # -- proof/proof.md --
    has_proof = len(atom["raw_content"]) > len(atom["raw_content"].split('\n')[0]) + 50

    proof_header = ""
    if not has_proof:
        proof_header = (
            "> [!WARNING] Created by LLM, needs to be reviewed\n"
            "> Original paper did not contain a proof for this statement.\n\n"
        )

    sa_links_in_proof = ""
    if subassets:
        sa_links_in_proof = "\n\n## Related Lemmas & Corollaries\n"
        for sa in subassets:
            fname = _subasset_filename(sa)
            sa_links_in_proof += f"- [{sa['type']} {sa['number']}]({fname})\n"

    (proof_dir / "proof.md").write_text(
        f"# Proof of {atom_type} {atom_number}\n\n"
        + proof_header
        + proof_content
        + sa_links_in_proof
    )

    # -- proof/sub-asset files --
    for sa in subassets:
        fname = _subasset_filename(sa)
        sa_proof = subasset_proofs.get(sa["number"], "")
        sa_content = (
            f"# {sa['type']} {sa['number']}\n\n"
            f"{sa.get('raw_content', '')}\n\n"
            f"## Proof\n\n{sa_proof}\n\n"
            f"---\n*Part of [{atom_type} {atom_number}](../index.md)*\n"
        )
        (proof_dir / fname).write_text(sa_content)

    # -- explanation/explanation{n}.md --
    for idx, expl in enumerate(explanations, 1):
        fname = f"explanation{idx}.md"
        (explanation_dir / fname).write_text(
            expl + f"\n\n---\n*Back to [{atom_type} {atom_number}](../index.md)*\n"
        )


# ---------------------------------------------------------------------------
# Phase 6: Interlinks pass
# ---------------------------------------------------------------------------

def interlinks_pass(state: dict):
    """Resolve bare atom-number refs in dependency links to proper slug links."""
    slug_map = state.get("slug_map", {})
    if not slug_map:
        return

    for slug in slug_map.values():
        index_path = config.OUTPUT_DIR / slug / "index.md"
        if not index_path.exists():
            continue

        text = index_path.read_text()

        def replace_dep(m: re.Match) -> str:
            display = m.group(1)
            num = m.group(2)
            real_slug = slug_map.get(num)
            if not real_slug:
                # Fallback: find a directory whose name starts with the number prefix
                num_prefix = num.replace('.', '-')
                glob_matches = sorted(config.OUTPUT_DIR.glob(f"{num_prefix}-*/"))
                if glob_matches:
                    real_slug = glob_matches[0].name
                else:
                    # No match: annotate as unresolved
                    return f"{display} *(unresolved: {num})*"
            return f"[{display}](../{real_slug}/index.md)"

        text = re.sub(
            r'\[([^\]]*)\]\(\.\./([0-9][0-9.]*)/index\.md\)',
            replace_dep,
            text,
        )
        index_path.write_text(text)


# ---------------------------------------------------------------------------
# Phase 7: structure.md
# ---------------------------------------------------------------------------

def generate_structure(atoms: list[dict], state: dict):
    """Generate structure.md with abstract, mermaid graph, and section listing."""
    template = load_prompt("generate_structure")
    slug_map = state.get("slug_map", {})
    atom_list = []
    for atom in atoms:
        num = atom.get("number", "")
        if num in slug_map:
            atom_list.append({
                "type": atom.get("type", ""),
                "number": num,
                "slug": slug_map[num],
                "dependencies": state.get("dependencies", {}).get(num, []),
                "preview": atom.get("raw_content", "")[:200],
            })

    prompt = render_prompt(template,
        atom_list_json=json.dumps(atom_list, indent=2),
    )
    content = call_llm(prompt)
    (config.OUTPUT_DIR / "structure.md").write_text(content)
    print("  Wrote output/structure.md")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    no_review = "--no-review" in sys.argv
    pdf_args = [a for a in sys.argv[1:] if not a.startswith("--")]

    if not pdf_args:
        print("Usage: uv run python pipeline.py paper.pdf [--no-review]")
        sys.exit(1)

    pdf_path = Path(pdf_args[0])
    if not pdf_path.exists():
        print(f"ERROR: File not found: {pdf_path}")
        sys.exit(1)

    print("=== Unified PDF → Atom Pipeline ===")
    print(f"Input:  {pdf_path}")
    print(f"Output: {config.OUTPUT_DIR}")
    if no_review:
        print("Mode:   --no-review (auto-accept all atoms)")
    print()

    state = load_state()

    # --- Phase 1: Chunked OCR ---
    corpus = run_phase1(str(pdf_path), state)

    # --- Phase 2: Regex atom extraction from full corpus ---
    print(f"\n--- Phase 2: Regex Atom Extraction ---")
    atoms = parse_atoms(corpus)
    atoms = assign_subassets(atoms)

    main_atoms = [a for a in atoms if a.get("type", "").upper() in MAIN_ATOM_TYPES]
    type_counts: dict[str, int] = {}
    for a in atoms:
        t = a.get("type", "?")
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"  Found {len(atoms)} atoms total, {len(main_atoms)} main")
    for t, c in sorted(type_counts.items()):
        print(f"    {t}: {c}")

    if not atoms:
        print("ERROR: No atoms extracted from corpus. Check OCR output and regex patterns.")
        sys.exit(1)

    # --- Phase 3: Interactive review (or auto-accept) ---
    print(f"\n--- Phase 3: Review ---")
    if no_review:
        # Auto-accept all main atoms not already in state
        accepted_nums = {a["number"] for a in state.get("accepted_atoms", [])}
        for a in main_atoms:
            if a["number"] not in accepted_nums:
                state["accepted_atoms"].append({
                    "number": a["number"],
                    "type": a["type"],
                    "custom_name": None,
                })
                accepted_nums.add(a["number"])
        save_state(state)
        print(f"  Auto-accepted {len(state['accepted_atoms'])} main atoms.")
        accepted = state["accepted_atoms"]
    else:
        accepted = review_loop(atoms, state)

    if not accepted:
        print("No atoms accepted. Exiting.")
        return

    print(f"\n{len(accepted)} atoms accepted for processing.")

    # --- Phase 4: Batch dependency finding ---
    print(f"\n--- Phase 4: Batch Dependency Finding ---")
    accepted_nums_set = {a["number"] for a in accepted}
    atoms_for_deps = [a for a in main_atoms if a["number"] in accepted_nums_set]
    already_found = set(state.get("dependencies", {}).keys())
    missing_deps = [a for a in atoms_for_deps if a["number"] not in already_found]

    if missing_deps:
        print(f"  Calling LLM once for {len(atoms_for_deps)} atoms...")
        dep_batch = find_all_dependencies_batch(atoms_for_deps)

        # Validate: only keep atom numbers that exist in the known set
        known_nums = {a["number"] for a in atoms}
        validated: dict[str, list[str]] = {}
        for num, deps in dep_batch.items():
            valid_deps = [d for d in deps if d in known_nums]
            dropped = [d for d in deps if d not in known_nums]
            if dropped:
                print(f"    [warn] {num}: dropping non-existent dep(s): {dropped}")
            validated[num] = valid_deps

        state["dependencies"] = {**state.get("dependencies", {}), **validated}
        save_state(state)
        print(f"  Dependencies found for {len(validated)} atoms.")
    else:
        print("  Using cached dependencies from state.")

    # --- Phase 2.5: Build embedding index for RAG ---
    emb_matrix, emb_paragraphs = build_embedding_index(corpus, state)

    # --- Phase 5: Per-atom processing and file writing ---
    print(f"\n--- Phase 5: LLM Processing & Writing ---")
    processed_numbers = set(state.get("processed", []))
    dependencies_map = state.get("dependencies", {})

    for acc in accepted:
        num = acc["number"]
        if num in processed_numbers:
            print(f"  [skip] {acc['type']} {num} (already processed)")
            continue

        # Find full atom data
        atom = next((a for a in atoms if a["number"] == num), None)
        if atom is None:
            print(f"  [warn] Atom {num} not found in parse results")
            continue

        print(f"\n  Processing {atom['type']} {atom['number']}...")

        # Generate slug + structured statement fields (1 call, with local + RAG context)
        print(f"    Generating slug and statement...")
        slug, statement, extras = generate_slug_and_statement(
            atom, state, emb_matrix=emb_matrix, emb_paragraphs=emb_paragraphs
        )
        atom["slug"] = slug
        state["slug_map"][num] = slug
        save_state(state)
        print(f"    Slug: {slug}")

        # Get sub-assets for this atom
        subassets = find_subassets_for_atom(atom, atoms)
        if subassets:
            sa_labels = [f"{s['type']} {s['number']}" for s in subassets]
            print(f"    Sub-assets: {sa_labels}")

        # Retrieve RAG context
        print(f"    Retrieving enriched context (RAG)...")
        enriched_ctx = retrieve_context(atom, emb_matrix, emb_paragraphs)

        # Generate proof + explanations + sub-asset content (1 call, enriched)
        print(f"    Generating proof, explanations and sub-asset content...")
        proof_content, explanations, subasset_proofs = generate_content_bundle(
            atom, subassets, statement, enriched_context=enriched_ctx
        )

        # Get pre-computed dependencies
        deps = dependencies_map.get(num, [])

        # Write files
        print(f"    Writing files to output/{slug}/...")
        write_atom_files(
            atom=atom,
            slug=slug,
            statement=statement,
            proof_content=proof_content,
            subassets=subassets,
            explanations=explanations,
            dependencies=deps,
            state=state,
            subasset_proofs=subasset_proofs,
            extras=extras,
        )

        state["processed"].append(num)
        save_state(state)
        print(f"    Done → output/{slug}/")

    # --- Phase 6: Interlinks pass ---
    print(f"\n--- Phase 6: Interlinks Pass ---")
    interlinks_pass(state)
    print("  Interlinks updated.")

    # --- Phase 7: structure.md ---
    print(f"\n--- Phase 7: Generating structure.md ---")
    generate_structure(atoms, state)

    print(f"\n=== Done! ===")
    print(f"Output written to: {config.OUTPUT_DIR}")
    print(f"Open {config.OUTPUT_DIR} as an Obsidian vault.")


if __name__ == "__main__":
    main()
