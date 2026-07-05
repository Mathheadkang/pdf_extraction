from tests.conftest import ROOT_DIR, load_isolated

ATOM_DIR = ROOT_DIR / "pdf_atomization"


def _load_atomize(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return load_isolated("atomize_module", ATOM_DIR / "atomize.py", ATOM_DIR / "config.py")


def test_parse_atoms_extracts_expected_fields(monkeypatch):
    az = _load_atomize(monkeypatch)
    corpus = (
        "Intro text.\n\n"
        "**THEOREM 2.11.** Every compact metric space is complete.\n\n"
        "Some proof text here.\n\n"
        "**DEFINITION 2.12.** A space is compact if ...\n"
    )
    atoms = az.parse_atoms(corpus)
    assert [a["type"] for a in atoms] == ["THEOREM", "DEFINITION"]
    assert [a["number"] for a in atoms] == ["2.11", "2.12"]


def test_parse_atoms_handles_empty_corpus(monkeypatch):
    az = _load_atomize(monkeypatch)
    assert az.parse_atoms("") == []


def test_assign_subassets_attaches_nearest_main_atom(monkeypatch):
    az = _load_atomize(monkeypatch)
    atoms = [
        {"type": "THEOREM", "number": "1.1", "parent": None},
        {"type": "REMARK", "number": "1.2", "parent": None},
    ]
    result = az.assign_subassets(atoms)
    assert result[1]["parent"] == "1.1"


def test_extract_json_object_returns_json_substring(monkeypatch):
    az = _load_atomize(monkeypatch)
    text = 'noise before ```json\n{"slug": "foo", "statement": "bar"}\n``` noise after'
    result = az.extract_json_object(text)
    assert result == '{"slug": "foo", "statement": "bar"}'


def test_extract_json_returns_empty_list_when_no_json(monkeypatch):
    az = _load_atomize(monkeypatch)
    assert az.extract_json("nothing here") == []
