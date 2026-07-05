import pytest

from tests.conftest import ROOT_DIR, load_isolated

ATOM_DIR = ROOT_DIR / "pdf_atomization"


def test_config_reads_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-456")
    cfg = load_isolated("pdf_atomization_config", ATOM_DIR / "config.py", ATOM_DIR / "config.py")
    assert cfg.GEMINI_API_KEY == "test-key-456"


def test_config_raises_when_api_key_missing(monkeypatch):
    # Prevent the real root .env (which has a real key) from being picked up,
    # so this test exercises the "nothing set" case regardless of dev machine state.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(KeyError):
        load_isolated("pdf_atomization_config", ATOM_DIR / "config.py", ATOM_DIR / "config.py")


def test_config_no_secret_left_in_toml():
    text = (ATOM_DIR / "config.toml").read_text()
    assert "api_key" not in text
