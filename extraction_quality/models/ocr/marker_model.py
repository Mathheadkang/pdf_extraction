"""Marker PDF extractor.

Marker is a fast, layout-aware converter that handles multi-column papers,
tables, and inline math. It outputs clean Markdown.

Install: uv pip install -e ".[marker]"
"""

from pathlib import Path

from models.base import BaseExtractor


class MarkerExtractor(BaseExtractor):
    name = "marker"

    def __init__(self, config: dict):
        super().__init__(config)

    def extract(self, pdf_path: Path) -> str:
        # marker-pdf >= 0.3 (current API)
        try:
            from marker.converters.pdf import PdfConverter
            from marker.models import create_model_dict
            from marker.config.parser import ConfigParser

            config_parser = ConfigParser({})
            converter = PdfConverter(
                config=config_parser.generate_config_dict(),
                artifact_dict=create_model_dict(),
            )
            rendered = converter(str(pdf_path))
            return rendered.markdown

        except ImportError:
            pass  # fall through to older API attempt

        try:
            # Older marker-pdf < 0.3 API
            from marker.convert import convert_single_pdf
            from marker.models import load_all_models
        except ImportError as e:
            raise ImportError(
                f"Marker dependencies not installed: {e}\n"
                'Run: uv pip install -e ".[marker]"'
            ) from e

        models = load_all_models()
        full_text, _, _ = convert_single_pdf(str(pdf_path), models)
        return full_text
