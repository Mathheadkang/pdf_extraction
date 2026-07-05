import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
EQ_DIR = ROOT_DIR / "extraction_quality"


@pytest.fixture
def router_module(monkeypatch):
    monkeypatch.syspath_prepend(str(EQ_DIR))
    sys.modules.pop("router", None)
    sys.modules.pop("models", None)
    import router as router_mod

    yield router_mod

    sys.modules.pop("router", None)
    sys.modules.pop("models", None)
    sys.path.remove(str(EQ_DIR))


def test_router_injects_all_four_secrets_from_env(monkeypatch, router_module):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("MATHPIX_APP_ID", "mathpix-id")
    monkeypatch.setenv("MATHPIX_APP_KEY", "mathpix-key")

    router = router_module.Router(EQ_DIR / "config.toml")

    assert router.config["llm"]["claude"]["api_key"] == "anthropic-secret"
    assert router.config["llm"]["openai"]["api_key"] == "openai-secret"
    assert router.config["llm"]["gemini"]["api_key"] == "gemini-secret"
    assert router.config["ocr"]["mathpix"]["app_id"] == "mathpix-id"
    assert router.config["ocr"]["mathpix"]["app_key"] == "mathpix-key"


def test_config_toml_has_no_literal_secrets():
    text = (EQ_DIR / "config.toml").read_text()
    assert "api_key" not in text
    assert "app_id  =" not in text
    assert "app_key =" not in text


def test_extractor_construction_does_not_call_network(monkeypatch, router_module):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")

    from models.llm.claude import ClaudeExtractor
    from models.llm.openai_gpt import OpenAIExtractor
    from models.llm.gemini import GeminiExtractor

    router = router_module.Router(EQ_DIR / "config.toml")

    claude = ClaudeExtractor(router.config)
    openai_extractor = OpenAIExtractor(router.config)
    gemini = GeminiExtractor(router.config)

    assert claude.client.api_key == "anthropic-secret"
    assert openai_extractor.client.api_key == "openai-secret"
    assert gemini.model_name == "gemini-2.0-flash"
