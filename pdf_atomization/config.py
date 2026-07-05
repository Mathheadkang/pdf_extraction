import os
import tomllib
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")

with open(BASE_DIR / "config.toml", "rb") as _f:
    _cfg = tomllib.load(_f)

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = _cfg["gemini"]["model"]

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PROMPTS_FILE = BASE_DIR / "prompts.md"
STATE_FILE = OUTPUT_DIR / ".state.json"

PAPER_FILE = DATA_DIR / _cfg["paper"]["filename"]

# Delay between Gemini API calls (seconds)
API_DELAY = 1.0
