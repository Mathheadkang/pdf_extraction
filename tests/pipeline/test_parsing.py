from tests.conftest import ROOT_DIR, load_isolated

PIPELINE_DIR = ROOT_DIR / "pipeline"


def _load_pipeline():
    return load_isolated("pipeline_module", PIPELINE_DIR / "pipeline.py", PIPELINE_DIR / "config.py")


def test_parse_atoms_extracts_expected_fields():
    pl = _load_pipeline()
    corpus = (
        "Some intro text.\n\n"
        "**THEOREM 2.11.** Every compact metric space is complete.\n\n"
        "Some proof text here.\n\n"
        "**DEFINITION 2.12.** A space is compact if ...\n"
    )
    atoms = pl.parse_atoms(corpus)
    assert [a["type"] for a in atoms] == ["THEOREM", "DEFINITION"]
    assert [a["number"] for a in atoms] == ["2.11", "2.12"]
    assert "Every compact metric space is complete" in atoms[0]["raw_content"]
    assert "A space is compact" in atoms[1]["raw_content"]


def test_parse_atoms_handles_empty_corpus():
    pl = _load_pipeline()
    assert pl.parse_atoms("") == []
    assert pl.parse_atoms("no atoms in this text") == []


def test_parse_atoms_deduplicates_plain_and_bold():
    pl = _load_pipeline()
    corpus = (
        "**THEOREM 3.1.** Bold statement.\n\n"
        "THEOREM 3.1. Plain restatement should be ignored as a dup.\n"
    )
    atoms = pl.parse_atoms(corpus)
    assert len(atoms) == 1
    assert atoms[0]["number"] == "3.1"


def test_split_into_paragraphs_respects_max_words():
    pl = _load_pipeline()
    long_para = " ".join(["word"] * 250)
    text = f"{long_para}\n\n{long_para}\n\n{long_para}"
    paragraphs = pl.split_into_paragraphs(text, max_words=300)
    assert len(paragraphs) >= 2
    for p in paragraphs:
        assert len(p.split()) <= 300 + 250  # allows one extra para to be folded in


def test_split_into_paragraphs_drops_short_fragments():
    pl = _load_pipeline()
    text = "ok\n\nThis is a proper paragraph with enough words to survive filtering easily."
    paragraphs = pl.split_into_paragraphs(text)
    assert all(len(p.strip()) > 20 for p in paragraphs)


def test_strip_watermarks_removes_known_patterns():
    pl = _load_pipeline()
    text = (
        "Real content line one.\n"
        "This content downloaded from 123.45.67.89 on Tue, 01 Jan 2026\n"
        "All use subject to https://about.jstor.org/terms\n"
        "Real content line two."
    )
    cleaned = pl._strip_watermarks(text)
    assert "jstor" not in cleaned.lower()
    assert "This content downloaded from" not in cleaned
    assert "Real content line one." in cleaned
    assert "Real content line two." in cleaned


def test_chunk_is_truncated_true_when_short():
    pl = _load_pipeline()
    assert pl._chunk_is_truncated("too short", num_pages=10) is True


def test_chunk_is_truncated_false_when_long_enough():
    pl = _load_pipeline()
    text = "x" * 900 * 10
    assert pl._chunk_is_truncated(text, num_pages=10) is False


def test_extract_json_object_parses_object_ignoring_latex_braces():
    pl = _load_pipeline()
    # extract_json_object scans for '{' before '[', so it returns the first
    # complete object it can decode via raw_decode (which tolerates the
    # LaTeX-style braces inside the string value).
    text = 'Here is the result:\n```json\n{"a": "$\\\\mathbb{R}^{n-1}$"}\n```'
    result = pl.extract_json_object(text)
    assert result == {"a": "$\\mathbb{R}^{n-1}$"}


def test_extract_json_object_returns_none_when_no_json():
    pl = _load_pipeline()
    assert pl.extract_json_object("no json here at all") is None
