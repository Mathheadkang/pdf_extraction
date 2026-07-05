"""Nougat (Meta) PDF extractor.

Nougat is a transformer-based OCR model fine-tuned on academic papers. It
outputs Mathpix Markdown (.mmd), which uses LaTeX-style math delimiters.
Works best on single-column papers with heavy math notation.

Install: uv pip install -e ".[nougat]"
Requires: ~4 GB RAM on CPU; GPU strongly recommended for large documents.
"""

import subprocess
import tempfile
from pathlib import Path

import pypdf
from tqdm import tqdm

from models.base import BaseExtractor


class NougatExtractor(BaseExtractor):
    name = "nougat"

    def __init__(self, config: dict):
        super().__init__(config)
        self.batch_size = config.get("ocr", {}).get("nougat", {}).get("batch_size", 1)

    def _count_pages(self, pdf_path: Path) -> int:
        try:
            with open(pdf_path, "rb") as f:
                return len(pypdf.PdfReader(f).pages)
        except Exception:
            return 0  # unknown; tqdm will show a spinner instead

    def extract(self, pdf_path: Path) -> str:
        # Verify nougat CLI is available (installed via nougat-ocr package)
        check = subprocess.run(["nougat", "--help"], capture_output=True)
        if check.returncode not in (0, 1):  # --help sometimes exits 1
            raise RuntimeError(
                'Nougat CLI not found. Run: uv pip install -e ".[nougat]"'
            )

        total_pages = self._count_pages(pdf_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                "nougat",
                str(pdf_path),
                "--out", tmpdir,
                "--batchsize", str(self.batch_size),
                "--no-skipping",   # don't skip pages with low confidence
            ]

            # Stream stderr to parse page-level progress
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            stderr_lines = []
            with tqdm(
                total=total_pages or None,
                desc=f"Nougat [{pdf_path.name}]",
                unit="page",
                dynamic_ncols=True,
            ) as pbar:
                for line in process.stderr:
                    stderr_lines.append(line)
                    # Nougat logs per-page lines containing "%" or "page"
                    if "page" in line.lower() or "%" in line:
                        pbar.update(1)

            process.wait()
            if process.returncode != 0:
                raise RuntimeError(
                    f"Nougat failed (exit {process.returncode}):\n"
                    + "".join(stderr_lines)
                )

            # Nougat writes <stem>.mmd into the output directory
            out_file = Path(tmpdir) / (pdf_path.stem + ".mmd")
            if not out_file.exists():
                stdout = process.stdout.read() if process.stdout else ""
                raise FileNotFoundError(
                    f"Expected nougat output at {out_file}.\n"
                    f"stdout: {stdout}\nstderr: {''.join(stderr_lines)}"
                )
            return out_file.read_text(encoding="utf-8")
