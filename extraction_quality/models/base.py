"""Abstract base class for all PDF extractors."""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseExtractor(ABC):
    # Subclasses must set this as a class-level string, e.g. name = "claude"
    name: str = ""

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def extract(self, pdf_path: Path) -> str:
        """Extract text and math from the PDF and return as a Markdown string."""
