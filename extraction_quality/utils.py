"""Shared utilities for PDF processing."""

import base64
from pathlib import Path

import fitz  # PyMuPDF


def pdf_to_images_base64(pdf_path: Path, dpi: int = 150) -> list[str]:
    """Render each PDF page to a base64-encoded PNG string."""
    doc = fitz.open(str(pdf_path))
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    images: list[str] = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat)
        images.append(base64.standard_b64encode(pix.tobytes("png")).decode())
    doc.close()
    return images


def load_prompt(name: str) -> str:
    """Load a prompt by filename stem from the prompts/ directory."""
    prompt_path = Path(__file__).parent / "prompts" / f"{name}.txt"
    return prompt_path.read_text(encoding="utf-8").strip()
