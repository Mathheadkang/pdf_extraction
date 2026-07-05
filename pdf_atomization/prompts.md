# Prompt Templates for PDF Atomization

All prompts are used verbatim by `atomize.py`. You can edit them freely.
Variables are indicated with `{curly_braces}`.

---

## parse_atoms

You will be given the raw text of a math research paper in markdown format.
Identify all major structural elements: THEOREM, PROPOSITION, DEFINITION, EXAMPLE, LEMMA, COROLLARY, REMARK, CLAIM.

For each element, output a JSON array where each object has:
- "type": one of THEOREM, PROPOSITION, DEFINITION, EXAMPLE, LEMMA, COROLLARY, REMARK, CLAIM
- "number": the decimal number (e.g. "2.11", "4.85")
- "line_start": approximate line number where it begins

Output only the JSON array, no commentary.

Paper text:
{paper_text}

---

## slug_and_statement

You are processing a math paper atom. In a single response, produce two things:
1. A short hyphenated slug (3–6 lowercase words) capturing the key mathematical content. Do NOT include the atom type or number.
2. The cleaned-up statement of the theorem/lemma/proposition/example — only the mathematical claim itself (hypotheses + conclusion). Keep all LaTeX intact, remove OCR artifacts and page numbers. Format as clean markdown with math in $...$ or $$...$$. Do NOT include any proof, explanation, or remarks — stop as soon as the statement ends.

Respond using EXACTLY this format (no preamble, no commentary, nothing else):

SLUG: your-slug-here
STATEMENT:
<statement text here, may be multiple lines>

Atom type: {atom_type}
Atom number: {atom_number}
Raw content:
{raw_content}

---

## assign_subassets

Given a main atom and a list of candidate sub-assets (lemmas, corollaries, remarks), determine which sub-assets logically belong to this atom's proof or discussion.

Main atom: {atom_type} {atom_number}
Statement: {statement_preview}

Candidate sub-assets:
{subassets_list}

Output a JSON array of the numbers (e.g. ["2.41", "2.48"]) that belong to this atom. If none clearly belong, output [].

---

## proof_explanations_subassets

You are building content for an Obsidian math vault. Given a theorem and its sub-assets, produce all of the following in one response.

Use the exact section headers below — they are parsed programmatically, do not alter them.

## Proof
A well-structured proof in markdown.
- Structure with clear logical steps.
- Reference sub-asset files by relative path, e.g. `[LEMMA 2.41](lemma-2-41.md)` (they are siblings in the same `proof/` directory).
- If the proof is missing or too sketchy, say so with a note at the top.
- Use LaTeX math notation.
- End with a **Key Ideas** bullet list.

## Explanation 1
An intuitive explanation for advanced students familiar with the subject.
- Use intuition, concrete analogies, and examples appropriate to the subject.
- Explain what the result "really says" in plain language.
- Connect to related concepts and highlight why the result matters.
- Link back to the atom index: `[{atom_type} {atom_number}](../index.md)`.

## Explanation 2
A second explanation from a different angle or with a complementary perspective.
- Link back to the atom index: `[{atom_type} {atom_number}](../index.md)`.

For each sub-asset listed below, add a section with the exact header `## Sub-asset: TYPE NUMBER` (e.g. `## Sub-asset: LEMMA 2.41`), containing the cleaned statement followed by its proof. End each with `*Part of [{atom_type} {atom_number}](../index.md)*`.

Atom type: {atom_type}
Atom number: {atom_number}
Statement:
{statement}

Sub-assets (produce one `## Sub-asset: TYPE NUMBER` section per entry):
{subassets}

Raw proof content (may be empty):
{raw_proof}

---

## find_all_dependencies

Given the full list of atoms from a math paper, identify for each atom which other atoms it directly depends on (cites, uses in its proof, or explicitly builds upon).

Rules:
- Only list direct dependencies, not transitive ones.
- An atom depends on another if it cites it in its statement, uses it in its proof, or its result is a direct consequence of the other.
- Include every atom number as a key, even if its dependency list is empty.

Respond with ONLY a JSON object (no markdown fences, no commentary) mapping each atom number to an array of the atom numbers it depends on:
{"2.11": ["1.27"], "4.85": ["2.11", "2.24"], "1.27": []}

Atoms (type, number, and content preview):
{atom_list_json}

---

## generate_structure

You are generating an overview document for an Obsidian math vault containing atoms from a math research paper.

Given the full list of atoms and their dependency graph, produce `structure.md` containing:

1. A brief abstract (2-3 sentences) of the paper's main contribution
2. A mermaid diagram showing the dependency flow between main atoms (use their slug names as node IDs)
3. A section for each section of the paper listing its atoms with one-line summaries (infer the section breakdown from the atom numbers)
4. A "Key Results" section highlighting the most important theorems and propositions

Atom list with slugs and dependencies:
{atom_list_json}

Use standard markdown links with relative paths from the `output/` root, e.g. `[THEOREM 2.11](2-11-integrable-function-distance-integral-estimate/index.md)`. Do NOT use `[[...]]` wiki links.
