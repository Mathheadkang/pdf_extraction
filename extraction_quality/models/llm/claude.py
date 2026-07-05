"""Claude vision-based PDF extractor."""

from pathlib import Path

import anthropic

from models.base import BaseExtractor
from utils import load_prompt, pdf_to_images_base64


class ClaudeExtractor(BaseExtractor):
    name = "claude"

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config["llm"]["claude"]
        self.client = anthropic.Anthropic(api_key=cfg["api_key"])
        self.model = cfg.get("model", "claude-opus-4-6")
        self.max_tokens = cfg.get("max_tokens", 4096)
        self.dpi = config.get("pdf", {}).get("dpi", 150)
        self.prompt = load_prompt("math_extraction")

    def extract(self, pdf_path: Path) -> str:
        images_b64 = pdf_to_images_base64(pdf_path, dpi=self.dpi)
        pages_md: list[str] = []

        for i, img_b64 in enumerate(images_b64, start=1):
            print(f"    Page {i}/{len(images_b64)} ...")
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": img_b64,
                                },
                            },
                            {"type": "text", "text": self.prompt},
                        ],
                    }
                ],
            )
            pages_md.append(response.content[0].text)

        return "\n\n---\n\n".join(pages_md)
