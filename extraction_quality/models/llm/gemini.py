"""Gemini vision-based PDF extractor.

Gemini supports direct PDF upload via the Files API, so we skip image conversion.
The PDF is split into chunks of `pages_per_chunk` pages and each chunk is sent
as a separate request to work around output-token limits.

Uses the current google-genai SDK (>= 1.0).
"""

import tempfile
from pathlib import Path

import fitz  # PyMuPDF

from google import genai
from google.genai import types

from models.base import BaseExtractor
from utils import load_prompt


class GeminiExtractor(BaseExtractor):
    name = "gemini"

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config["llm"]["gemini"]
        self.client = genai.Client(api_key=cfg["api_key"])
        self.model_name = cfg.get("model", "gemini-2.0-flash")
        self.max_output_tokens = cfg.get("max_output_tokens", 8192)
        self.pages_per_chunk = cfg.get("pages_per_chunk", 10)
        self.prompt = load_prompt("math_extraction")

    def _upload_chunk(self, chunk_bytes: bytes) -> genai.types.File:
        """Upload a PDF chunk (raw bytes) to the Gemini Files API."""
        return self.client.files.upload(
            file=chunk_bytes,
            config=types.UploadFileConfig(mime_type="application/pdf"),
        )

    def _process_chunk(self, chunk_path: Path, chunk_index: int, total_chunks: int) -> str:
        """Upload one PDF chunk, query the model, delete the upload, return markdown."""
        print(f"    Uploading chunk {chunk_index}/{total_chunks} ...")
        with open(chunk_path, "rb") as f:
            uploaded = self.client.files.upload(
                file=f,
                config=types.UploadFileConfig(mime_type="application/pdf"),
            )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    types.Part.from_uri(file_uri=uploaded.uri, mime_type="application/pdf"),
                    self.prompt,
                ],
                config=types.GenerateContentConfig(
                    max_output_tokens=self.max_output_tokens,
                ),
            )
            return response.text
        finally:
            # Always clean up the uploaded file to avoid quota accumulation
            self.client.files.delete(name=uploaded.name)

    def extract(self, pdf_path: Path) -> str:
        doc = fitz.open(str(pdf_path))
        total_pages = len(doc)
        chunk_size = self.pages_per_chunk

        # Build list of (start, end) page ranges (0-indexed, end exclusive)
        ranges = [
            (start, min(start + chunk_size, total_pages))
            for start in range(0, total_pages, chunk_size)
        ]
        total_chunks = len(ranges)

        if total_chunks == 1:
            # Single chunk — upload the original file directly
            doc.close()
            return self._process_chunk(pdf_path, 1, 1)

        results: list[str] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for i, (start, end) in enumerate(ranges, start=1):
                # Write the page slice to a temp PDF
                chunk_doc = fitz.open()
                chunk_doc.insert_pdf(doc, from_page=start, to_page=end - 1)
                chunk_path = Path(tmp_dir) / f"chunk_{i:03d}.pdf"
                chunk_doc.save(str(chunk_path))
                chunk_doc.close()

                page_range_str = f"pp. {start + 1}–{end}"
                print(f"    Processing {page_range_str} ...")
                results.append(self._process_chunk(chunk_path, i, total_chunks))

        doc.close()
        return "\n\n---\n\n".join(results)
