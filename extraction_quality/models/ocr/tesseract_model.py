"""Tesseract OCR-based PDF extractor.

General-purpose OCR. Math quality is limited unless the optional
tesseract-ocr-equ language pack is installed (set lang = "eng+equ" in config).

Install wrapper: uv pip install -e ".[tesseract]"
Install binary:  brew install tesseract          (macOS)
                 sudo apt install tesseract-ocr  (Debian/Ubuntu)
"""

from pathlib import Path

from models.base import BaseExtractor


class TesseractExtractor(BaseExtractor):
    name = "tesseract"

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get("ocr", {}).get("tesseract", {})
        self.lang = cfg.get("lang", "eng")
        self.dpi = config.get("pdf", {}).get("dpi", 150)

    def extract(self, pdf_path: Path) -> str:
        try:
            import pytesseract
            from pdf2image import convert_from_path
        except ImportError as e:
            raise ImportError(
                f"Tesseract dependencies not installed: {e}\n"
                'Run: uv pip install -e ".[tesseract]"  and  brew install tesseract'
            ) from e

        images = convert_from_path(str(pdf_path), dpi=self.dpi)
        pages_text: list[str] = []

        for i, image in enumerate(images, start=1):
            print(f"    Page {i}/{len(images)} ...")
            # --psm 6: assume a uniform block of text (good for papers)
            text = pytesseract.image_to_string(image, lang=self.lang, config="--psm 6")
            pages_text.append(text.strip())

        return "\n\n---\n\n".join(pages_text)
