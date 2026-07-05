"""PyMuPDF4LLM extractor.

Fast text-layer extraction — no OCR, no API keys. Works well on born-digital
PDFs. Falls back gracefully on scanned PDFs (output will be sparse).
"""

from pathlib import Path

import pymupdf4llm

from models.base import BaseExtractor


class PyMuPDFExtractor(BaseExtractor):
    name = "pymupdf"

    def __init__(self, config: dict):
        super().__init__(config)

    def extract(self, pdf_path: Path) -> str:
        return pymupdf4llm.to_markdown(str(pdf_path))
