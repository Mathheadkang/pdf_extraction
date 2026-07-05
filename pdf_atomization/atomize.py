#!/usr/local/bin/python3
"""
atomize.py — PDF Atomization Pipeline for Obsidian Vault
Transforms a math research paper into atomic Obsidian notes.
"""

import json
import re
import sys
import time
from pathlib import Path

from google import genai

import config

# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompts() -> dict[str, str]:
    """Parse prompts.md into a dict keyed by section name.

    Sections are delimited by lines containing only '---'.
    Each section must start with a '## name' heading.
    This means '##' headings *inside* a prompt body are safe.
    """
    text = config.PROMPTS_FILE.read_text()
    prompts = {}
    blocks = re.split(r'\n+---\n+', text)
    for block in blocks:
        block = block.strip()
        m = re.match(r'^## (.+?)\n(.+)$', block, re.DOTALL)
        if m:
            name = m.group(1).strip()
            content = m.group(2).strip()
            prompts[name] = content
    return prompts


def render_prompt(template: str, **kwargs) -> str:
    """Safe template rendering: replaces {key} placeholders only for known keys.
    Unlike str.format(), this does not interpret unknown {curly} as placeholders,
    so LaTeX like $N^{n-1}$ is left untouched."""
    for key, value in kwargs.items():
        template = template.replace("{" + key + "}", str(value))
    return template


# ---------------------------------------------------------------------------
# Phase 1: Parse atoms (regex, no LLM)
# ---------------------------------------------------------------------------

ATOM_TYPES = ["THEOREM", "PROPOSITION", "DEFINITION", "EXAMPLE",
              "LEMMA", "COROLLARY", "REMARK", "CLAIM"]

MAIN_ATOM_TYPES = {"THEOREM", "PROPOSITION", "DEFINITION", "EXAMPLE"}
SUB_ASSET_TYPES = {"LEMMA", "COROLLARY", "REMARK", "CLAIM"}

# Pattern: **THEOREM 2.11.** or **THEOREM 2.11** (with or without trailing dot)
ATOM_PATTERN = re.compile(
    r'^\*\*(' + '|'.join(ATOM_TYPES) + r')\s+([\d]+(?:\.[\d]+)*)\.?\*\*',
    re.MULTILINE | re.IGNORECASE
)


def parse_atoms(paper_text: str) -> list[dict]:
    """Phase 1: Extract all atoms from paper text via regex."""
    lines = paper_text.split('\n')
    line_index = {}  # char_offset -> line_number
    offset = 0
    for i, line in enumerate(lines):
        line_index[offset] = i + 1
        offset += len(line) + 1  # +1 for newline

    def char_to_line(char_pos: int) -> int:
        # Find nearest line start
        best = 1
        for off, ln in line_index.items():
            if off <= char_pos:
                best = ln
        return best

    matches = list(ATOM_PATTERN.finditer(paper_text))
    atoms = []
    for idx, m in enumerate(matches):
        atom_type = m.group(1).upper()
        atom_number = m.group(2)
        line_start = char_to_line(m.start())

        # Content runs to next match or end of text
        content_start = m.start()
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(paper_text)
        raw_content = paper_text[content_start:content_end].strip()

        atoms.append({
            "type": atom_type,
            "number": atom_number,
            "line_start": line_start,
            "raw_content": raw_content,
            "slug": None,
            "parent": None,
        })

    return atoms


def assign_subassets(atoms: list[dict]) -> list[dict]:
    """Attach sub-assets to the nearest preceding main atom."""
    last_main_idx = None
    for i, atom in enumerate(atoms):
        if atom["type"] in MAIN_ATOM_TYPES:
            last_main_idx = i
        elif atom["type"] in SUB_ASSET_TYPES:
            if last_main_idx is not None:
                atom["parent"] = atoms[last_main_idx]["number"]
    return atoms


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def load_state() -> dict:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if config.STATE_FILE.exists():
        return json.loads(config.STATE_FILE.read_text())
    return {"accepted_atoms": [], "processed": [], "slug_map": {}}


def save_state(state: dict):
    config.STATE_FILE.write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# Phase 2: Interactive review loop
# ---------------------------------------------------------------------------

def review_loop(atoms: list[dict], state: dict) -> list[dict]:
    """Let user accept/skip each main atom. Returns accepted list."""
    accepted_numbers = {a["number"] for a in state["accepted_atoms"]}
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
        print(f"\n--- {atom['type']} {atom['number']} (line {atom['line_start']}) ---")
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
                for a in remaining:
                    if a["number"] not in {x["number"] for x in state["accepted_atoms"]}:
                        state["accepted_atoms"].append({
                            "number": a["number"],
                            "type": a["type"],
                            "custom_name": None,
                        })
                save_state(state)
                print(f"  Accepted all remaining ({len(remaining)} atoms).")
                return state["accepted_atoms"]
            else:
                print("  Unknown command.")

    return state["accepted_atoms"]


# ---------------------------------------------------------------------------
# Gemini helpers
# ---------------------------------------------------------------------------

_client = None

def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            print("ERROR: GEMINI_API_KEY not set. Export it as an environment variable.")
            sys.exit(1)
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def call_llm(prompt: str) -> str:
    """Call Gemini and return response text."""
    client = get_client()
    time.sleep(config.API_DELAY)
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[prompt],
    )
    return response.text.strip()


def extract_json(text: str):
    """Extract first JSON array or object from LLM response."""
    # Try to find JSON array
    m = re.search(r'\[.*?\]', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    # Try JSON object
    m = re.search(r'\{.*?\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return []


def extract_json_object(text: str) -> str:
    """Extract first valid JSON object or array from LLM response.

    Uses json.JSONDecoder.raw_decode() so LaTeX braces inside string values
    (e.g. $\\mathbb{R}^{n-1}$) do NOT confuse the parser.
    """
    # Strip markdown code fences
    text = re.sub(r'```(?:json)?\s*', '', text)
    text = re.sub(r'```', '', text)

    decoder = json.JSONDecoder()
    # Scan for the first '{' or '[' and attempt a proper parse from there
    for start_char in ('{', '['):
        idx = 0
        while True:
            pos = text.find(start_char, idx)
            if pos == -1:
                break
            try:
                _, end = decoder.raw_decode(text, pos)
                return text[pos:end]
            except json.JSONDecodeError:
                idx = pos + 1
    return text.strip()


# ---------------------------------------------------------------------------
# Phase 3: LLM Processing
# ---------------------------------------------------------------------------

def generate_slug_and_statement(prompts: dict, atom: dict, state: dict) -> tuple[str, str]:
    """Batch call: generate slug + extract statement in one LLM call.

    Response format (simple key/value, not JSON, to avoid LLM newline-escaping issues):
        SLUG: your-slug-here
        STATEMENT:
        <multi-line statement>
    """
    prompt = render_prompt(prompts["slug_and_statement"],
        atom_type=atom["type"],
        atom_number=atom["number"],
        raw_content=atom["raw_content"],
    )
    raw = call_llm(prompt)

    raw_slug = "atom"
    statement = atom["raw_content"]

    # Parse SLUG: line
    slug_m = re.search(r'^SLUG:\s*(.+)$', raw, re.MULTILINE | re.IGNORECASE)
    if slug_m:
        raw_slug = slug_m.group(1).strip()

    # Parse STATEMENT: everything after the STATEMENT: marker
    stmt_m = re.search(r'^STATEMENT:\s*\n(.*)', raw, re.MULTILINE | re.IGNORECASE | re.DOTALL)
    if stmt_m:
        statement = stmt_m.group(1).strip()

    # Check for custom name from review (overrides LLM slug, keeps LLM statement)
    accepted = next((a for a in state["accepted_atoms"] if a["number"] == atom["number"]), None)
    if accepted and accepted.get("custom_name"):
        raw_slug = accepted["custom_name"]

    slug = re.sub(r'[^a-z0-9-]', '-', raw_slug.lower().strip())
    slug = re.sub(r'-+', '-', slug).strip('-')
    if not slug:
        slug = "atom"
    return f"{atom['number'].replace('.', '-')}-{slug}", statement


def find_subassets_for_atom(atom: dict, all_atoms: list[dict]) -> list[dict]:
    """Get sub-assets assigned to this atom."""
    return [a for a in all_atoms if a.get("parent") == atom["number"]]


def parse_content_bundle(text: str, subassets: list[dict]) -> tuple[str, list[str], dict[str, str]]:
    """Parse structured output from proof_explanations_subassets prompt."""
    parts = re.split(r'^(## .+)$', text, flags=re.MULTILINE)
    sections: dict[str, str] = {}
    current_key: str | None = None
    for part in parts:
        if part.startswith('## '):
            current_key = part[3:].strip()
            sections[current_key] = ''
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


def generate_content_bundle(prompts: dict, atom: dict, subassets: list[dict],
                             statement: str) -> tuple[str, list[str], dict[str, str]]:
    """Single LLM call: proof + explanations + all sub-asset content."""
    subassets_text = "\n".join(
        f"- {a['type']} {a['number']}: {a['raw_content'][:300]}"
        for a in subassets
    ) or "(none)"

    prompt = render_prompt(prompts["proof_explanations_subassets"],
        atom_type=atom["type"],
        atom_number=atom["number"],
        statement=statement,
        subassets=subassets_text,
        raw_proof=atom["raw_content"],
    )
    raw = call_llm(prompt)
    return parse_content_bundle(raw, subassets)


def find_all_dependencies_batch(prompts: dict, atoms: list[dict]) -> dict[str, list[str]]:
    """Single LLM call to find all atom dependencies at once."""
    atom_list = [
        {"type": a["type"], "number": a["number"], "preview": a["raw_content"][:300]}
        for a in atoms
    ]
    prompt = render_prompt(prompts["find_all_dependencies"],
        atom_list_json=json.dumps(atom_list, indent=2),
    )
    raw = call_llm(prompt)
    try:
        result = json.loads(extract_json_object(raw))
        if isinstance(result, dict):
            return result
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# Phase 4: Write files
# ---------------------------------------------------------------------------

def write_atom_files(atom: dict, slug: str, statement: str, proof_content: str,
                     subassets: list[dict], explanations: list[str],
                     dependencies: list[str], state: dict, subasset_proofs: dict):
    atom_dir = config.OUTPUT_DIR / slug
    proof_dir = atom_dir / "proof"
    explanation_dir = atom_dir / "explanation"

    atom_dir.mkdir(parents=True, exist_ok=True)
    proof_dir.mkdir(exist_ok=True)
    explanation_dir.mkdir(exist_ok=True)

    # -- index.md --
    dep_links = ""
    if dependencies:
        slug_map = state.get("slug_map", {})
        links = []
        for dep_num in dependencies:
            dep_slug = slug_map.get(dep_num, dep_num)
            links.append(f"- [{dep_num}](../{dep_slug}/index.md)")
        dep_links = "\n## Dependencies\n" + "\n".join(links)

    subasset_links = ""
    if subassets:
        links = []
        for sa in subassets:
            fname = _subasset_filename(sa)
            links.append(f"- [{sa['type']} {sa['number']}](proof/{fname})")
        subasset_links = "\n## Sub-assets\n" + "\n".join(links)

    index_content = f"# {atom['type']} {atom['number']}\n\n{statement}\n"

    if dep_links:
        index_content += dep_links + "\n"
    if subasset_links:
        index_content += subasset_links + "\n"

    expl_links = "\n".join(
        f"- [Explanation {i}](explanation/explanation{i}.md)"
        for i in range(1, len(explanations) + 1)
    ) or "- [Explanation 1](explanation/explanation1.md)"

    index_content += f"\n## Proofs & Explanations\n- [Proof](proof/proof.md)\n{expl_links}\n"
    (atom_dir / "index.md").write_text(index_content)

    # -- proof/proof.md --
    has_proof = len(atom["raw_content"]) > len(atom["raw_content"].split('\n')[0]) + 50

    proof_header = ""
    if not has_proof:
        proof_header = "> [!WARNING] Created by LLM, needs to be reviewed\n> Original paper did not contain a proof for this statement.\n\n"

    # Add sub-asset links in proof
    sa_links_in_proof = ""
    if subassets:
        sa_links_in_proof = "\n\n## Related Lemmas & Corollaries\n"
        for idx, sa in enumerate(subassets, 1):
            fname = _subasset_filename(sa)
            sa_links_in_proof += f"- [{sa['type']} {sa['number']}]({fname})\n"

    (proof_dir / "proof.md").write_text(
        f"# Proof of {atom['type']} {atom['number']}\n\n"
        + proof_header
        + proof_content
        + sa_links_in_proof
    )

    # -- proof/lemma{n}.md, corollary{n}.md -- (sub-assets)
    sa_counts: dict[str, int] = {}
    for sa in subassets:
        sa_type = sa["type"].lower()
        sa_counts[sa_type] = sa_counts.get(sa_type, 0) + 1
        fname = _subasset_filename(sa)

        sa_statement = sa["raw_content"]
        sa_proof = subasset_proofs.get(sa["number"], "")

        sa_content = f"""# {sa['type']} {sa['number']}

{sa_statement}

## Proof

{sa_proof}

---
*Part of [{atom['type']} {atom['number']}](../index.md)*
"""
        (proof_dir / fname).write_text(sa_content)

    # -- explanation/explanation{n}.md --
    for idx, expl in enumerate(explanations, 1):
        fname = f"explanation{idx}.md"
        (explanation_dir / fname).write_text(
            expl + f"\n\n---\n*Back to [{atom['type']} {atom['number']}](../index.md)*\n"
        )


def _subasset_filename(sa: dict) -> str:
    """Generate filename for a sub-asset."""
    num_safe = sa["number"].replace(".", "-")
    return f"{sa['type'].lower()}-{num_safe}.md"


# ---------------------------------------------------------------------------
# Phase 5: Interlinks pass
# ---------------------------------------------------------------------------

def interlinks_pass(state: dict):
    """Update all index.md files to resolve dependency numbers to slug wiki-links."""
    slug_map = state.get("slug_map", {})
    if not slug_map:
        return

    for slug in slug_map.values():
        index_path = config.OUTPUT_DIR / slug / "index.md"
        if not index_path.exists():
            continue

        text = index_path.read_text()
        # Replace [display](../NUMBER/index.md) links where NUMBER is a bare atom number
        def replace_dep(m):
            display = m.group(1)
            num = m.group(2)
            real_slug = slug_map.get(num, num)
            return f"[{display}](../{real_slug}/index.md)"

        # Pattern: [display](../NUMBER/index.md) where NUMBER is a bare atom number
        text = re.sub(
            r'\[([^\]]*)\]\(\.\./([0-9][0-9.]*)/index\.md\)',
            replace_dep,
            text
        )
        index_path.write_text(text)


# ---------------------------------------------------------------------------
# Phase 6: structure.md
# ---------------------------------------------------------------------------

def generate_structure(prompts: dict, all_atoms: list[dict], state: dict):
    slug_map = state.get("slug_map", {})
    atom_list_for_prompt = []
    for atom in all_atoms:
        if atom["number"] in slug_map:
            atom_list_for_prompt.append({
                "type": atom["type"],
                "number": atom["number"],
                "slug": slug_map[atom["number"]],
                "dependencies": state.get("dependencies", {}).get(atom["number"], []),
                "preview": atom["raw_content"][:200],
            })

    prompt = render_prompt(prompts["generate_structure"],
        atom_list_json=json.dumps(atom_list_for_prompt, indent=2),
    )
    content = call_llm(prompt)
    (config.OUTPUT_DIR / "structure.md").write_text(content)
    print("  Wrote output/structure.md")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    print("=== PDF Atomization Pipeline ===\n")

    # Load paper
    if not config.PAPER_FILE.exists():
        print(f"ERROR: Paper file not found: {config.PAPER_FILE}")
        sys.exit(1)

    paper_text = config.PAPER_FILE.read_text()
    print(f"Loaded paper: {len(paper_text):,} chars, {paper_text.count(chr(10)):,} lines")

    # Load prompts
    prompts = load_prompts()
    print(f"Loaded {len(prompts)} prompt templates: {', '.join(prompts.keys())}")

    # Load state (for resuming)
    state = load_state()
    print(f"State: {len(state['accepted_atoms'])} accepted atoms, "
          f"{len(state['processed'])} processed\n")

    # Phase 1: Parse
    print("--- Phase 1: Parsing atoms ---")
    atoms = parse_atoms(paper_text)
    atoms = assign_subassets(atoms)
    main_atoms = [a for a in atoms if a["type"] in MAIN_ATOM_TYPES]
    sub_atoms = [a for a in atoms if a["type"] in SUB_ASSET_TYPES]
    print(f"Found {len(atoms)} total atoms: {len(main_atoms)} main, {len(sub_atoms)} sub-assets")

    type_counts = {}
    for a in atoms:
        type_counts[a["type"]] = type_counts.get(a["type"], 0) + 1
    for t, c in sorted(type_counts.items()):
        print(f"  {t}: {c}")

    # Phase 2: Review
    print("\n--- Phase 2: Interactive Review ---")
    accepted = review_loop(atoms, state)
    if not accepted:
        print("No atoms accepted. Exiting.")
        return

    print(f"\n{len(accepted)} atoms accepted for processing.")

    # Phase 2.5: Batch dependency finding (1 LLM call total)
    print("\n--- Phase 2.5: Finding All Dependencies (batch) ---")
    accepted_nums = {a["number"] for a in accepted}
    atoms_for_deps = [a for a in main_atoms if a["number"] in accepted_nums]
    already_found = set(state.get("dependencies", {}).keys())
    missing_deps = [a for a in atoms_for_deps if a["number"] not in already_found]
    if missing_deps:
        print(f"  Calling LLM once for {len(atoms_for_deps)} atoms...")
        dep_batch = find_all_dependencies_batch(prompts, atoms_for_deps)
        state["dependencies"] = {**state.get("dependencies", {}), **dep_batch}
        save_state(state)
        print(f"  Dependencies found for {len(dep_batch)} atoms.")
    else:
        print("  Using cached dependencies from state.")

    # Phase 3 & 4: LLM processing and file writing
    print("\n--- Phase 3+4: LLM Processing & Writing ---")
    processed_numbers = set(state["processed"])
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

        # Generate slug + statement (1 call)
        print(f"    Generating slug and statement...")
        slug, statement = generate_slug_and_statement(prompts, atom, state)
        atom["slug"] = slug
        state["slug_map"][num] = slug
        save_state(state)
        print(f"    Slug: {slug}")

        # Get sub-assets for this atom
        subassets = find_subassets_for_atom(atom, atoms)
        print(f"    Sub-assets: {len(subassets)}")

        # Generate proof + explanations + sub-asset content (1 call)
        print(f"    Generating proof, explanations and sub-asset content...")
        proof_content, explanations, subasset_proofs = generate_content_bundle(
            prompts, atom, subassets, statement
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
        )

        # Mark processed
        state["processed"].append(num)
        save_state(state)
        print(f"    Done: output/{slug}/")

    # Phase 5: Interlinks
    print("\n--- Phase 5: Interlinks Pass ---")
    interlinks_pass(state)
    print("  Interlinks updated.")

    # Phase 6: structure.md
    print("\n--- Phase 6: Generating structure.md ---")
    generate_structure(prompts, atoms, state)

    print("\n=== Done! ===")
    print(f"Output written to: {config.OUTPUT_DIR}")
    print(f"Open {config.OUTPUT_DIR} as an Obsidian vault.")


if __name__ == "__main__":
    main()
