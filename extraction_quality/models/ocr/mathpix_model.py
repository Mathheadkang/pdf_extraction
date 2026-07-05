"""Mathpix API-based PDF extractor.

Mathpix is a commercial OCR service specialized for math and LaTeX. It
produces high-quality Mathpix Markdown (.mmd) with accurate formula rendering.

Requires an account at https://mathpix.com — set app_id and app_key in config.toml.
"""

import time
from pathlib import Path

import requests

from models.base import BaseExtractor

_UPLOAD_URL = "https://api.mathpix.com/v3/pdf"
_STATUS_URL  = "https://api.mathpix.com/v3/pdf/{pdf_id}"
_RESULT_URL  = "https://api.mathpix.com/v3/pdf/{pdf_id}.mmd"

_CONVERSION_OPTIONS = (
    '{"conversion_formats": {"mmd": true}, '
    '"math_inline_delimiters": ["$", "$"], '
    '"math_display_delimiters": ["$$", "$$"]}'
)


class MathpixExtractor(BaseExtractor):
    name = "mathpix"

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config["ocr"]["mathpix"]
        self._headers = {
            "app_id":  cfg["app_id"],
            "app_key": cfg["app_key"],
        }

    def extract(self, pdf_path: Path) -> str:
        # 1. Upload PDF
        print("    Uploading PDF to Mathpix ...")
        with open(pdf_path, "rb") as f:
            resp = requests.post(
                _UPLOAD_URL,
                headers=self._headers,
                files={"file": f},
                data={"options_json": _CONVERSION_OPTIONS},
                timeout=60,
            )
        resp.raise_for_status()
        pdf_id = resp.json()["pdf_id"]

        # 2. Poll until processing completes (max ~5 min)
        status_url = _STATUS_URL.format(pdf_id=pdf_id)
        print("    Waiting for Mathpix processing ", end="", flush=True)
        for _ in range(60):
            time.sleep(5)
            status_resp = requests.get(status_url, headers=self._headers, timeout=30)
            status_resp.raise_for_status()
            status = status_resp.json().get("status")
            print(".", end="", flush=True)
            if status == "completed":
                break
            if status == "error":
                print()
                raise RuntimeError(f"Mathpix error: {status_resp.json()}")
        else:
            print()
            raise TimeoutError("Mathpix processing timed out after 5 minutes.")
        print(" done.")

        # 3. Fetch Mathpix Markdown result
        result_url = _RESULT_URL.format(pdf_id=pdf_id)
        result_resp = requests.get(result_url, headers=self._headers, timeout=60)
        result_resp.raise_for_status()
        return result_resp.text
