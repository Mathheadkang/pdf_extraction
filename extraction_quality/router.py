"""Router — dispatches PDF extraction to the configured model(s) and saves output."""

import os
import tomllib
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from models.llm.claude import ClaudeExtractor
from models.llm.openai_gpt import OpenAIExtractor
from models.llm.gemini import GeminiExtractor
from models.ocr.nougat_model import NougatExtractor
from models.ocr.marker_model import MarkerExtractor
from models.ocr.pymupdf_model import PyMuPDFExtractor
from models.ocr.tesseract_model import TesseractExtractor
from models.ocr.mathpix_model import MathpixExtractor

# Registry: key used in config.toml [model] active and --model CLI flag
_REGISTRY: dict[str, type] = {
    "claude":    ClaudeExtractor,
    "openai":    OpenAIExtractor,
    "gemini":    GeminiExtractor,
    "nougat":    NougatExtractor,
    "marker":    MarkerExtractor,
    "pymupdf":   PyMuPDFExtractor,
    "tesseract": TesseractExtractor,
    "mathpix":   MathpixExtractor,
}


class Router:
    def __init__(self, config_path: Path):
        load_dotenv(config_path.parent.parent / ".env")

        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)

        self.config.setdefault("llm", {}).setdefault("claude", {})["api_key"] = os.environ.get("ANTHROPIC_API_KEY", "")
        self.config["llm"].setdefault("openai", {})["api_key"] = os.environ.get("OPENAI_API_KEY", "")
        self.config["llm"].setdefault("gemini", {})["api_key"] = os.environ.get("GEMINI_API_KEY", "")
        mathpix_cfg = self.config.setdefault("ocr", {}).setdefault("mathpix", {})
        mathpix_cfg["app_id"] = os.environ.get("MATHPIX_APP_ID", "")
        mathpix_cfg["app_key"] = os.environ.get("MATHPIX_APP_KEY", "")

        config_dir = config_path.parent
        output_rel = self.config.get("output", {}).get("dir", "output")
        self.output_dir = config_dir / output_rel
        self.output_dir.mkdir(exist_ok=True)

    def _build_extractors(self, model_override: str | None) -> list:
        active = model_override or self.config["model"]["active"]

        if active == "all":
            return [cls(self.config) for cls in _REGISTRY.values()]

        if active not in _REGISTRY:
            available = ", ".join(f'"{k}"' for k in _REGISTRY)
            raise ValueError(
                f'Unknown model "{active}". Available: {available}, or "all".'
            )

        return [_REGISTRY[active](self.config)]

    def run(self, pdf_path: Path, model_override: str | None = None) -> None:
        extractors = self._build_extractors(model_override)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for extractor in extractors:
            print(f"[{extractor.name}] Extracting {pdf_path.name} ...")
            try:
                result = extractor.extract(pdf_path)
                out_name = f"{pdf_path.stem}_{extractor.name}_{timestamp}.md"
                out_file = self.output_dir / out_name
                out_file.write_text(result, encoding="utf-8")
                print(f"[{extractor.name}] Saved → {out_file.relative_to(self.output_dir.parent)}\n")
            except Exception as exc:
                print(f"[{extractor.name}] ERROR: {exc}\n")
