#!/usr/bin/env python3
"""Entry point for PDF extraction quality testing.

Usage:
    python main.py pdf_data/paper.pdf
    python main.py pdf_data/paper.pdf --model claude
    python main.py pdf_data/paper.pdf --model all
    python main.py pdf_data/paper.pdf --config /path/to/other_config.toml
"""

import argparse
import sys
from pathlib import Path

from router import Router


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract text and math from a PDF using various models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Models: claude | openai | gemini | nougat | marker | pymupdf | tesseract | mathpix | all\n"
            "Default model is set in config.toml → [model] active"
        ),
    )
    parser.add_argument("pdf", type=Path, help="Path to the input PDF file")
    parser.add_argument(
        "--model",
        metavar="NAME",
        help="Override the active model from config.toml (use 'all' to run every model)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "config.toml",
        help="Path to config TOML file (default: config.toml next to main.py)",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        print(f"Error: PDF not found: {args.pdf}", file=sys.stderr)
        sys.exit(1)

    if not args.config.exists():
        print(f"Error: Config not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    router = Router(config_path=args.config)
    router.run(pdf_path=args.pdf, model_override=args.model)


if __name__ == "__main__":
    main()
