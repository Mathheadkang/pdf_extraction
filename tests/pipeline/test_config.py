from tests.conftest import ROOT_DIR, load_isolated

PIPELINE_DIR = ROOT_DIR / "pipeline"


def test_config_reads_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    cfg = load_isolated("pipeline_config", PIPELINE_DIR / "config.py", PIPELINE_DIR / "config.py")
    assert cfg.GEMINI_API_KEY == "test-key-123"


def test_config_model_read_from_toml(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    cfg = load_isolated("pipeline_config", PIPELINE_DIR / "config.py", PIPELINE_DIR / "config.py")
    assert cfg.GEMINI_MODEL == "gemini-2.0-flash"


def test_config_no_secret_left_in_toml():
    text = (PIPELINE_DIR / "config.toml").read_text()
    assert "api_key" not in text
