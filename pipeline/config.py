import os
import tomllib
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")

_cfg_path = BASE_DIR / "config.toml"
if _cfg_path.exists():
    with open(_cfg_path, "rb") as _f:
        _cfg = tomllib.load(_f)
    GEMINI_MODEL = _cfg.get("gemini", {}).get("model", "gemini-2.0-flash")
else:
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

OUTPUT_DIR = BASE_DIR / "output"
PROMPTS_DIR = BASE_DIR / "prompts"
STATE_FILE = OUTPUT_DIR / ".state.json"
EMBEDDING_CACHE = OUTPUT_DIR / ".embedding_cache.npz"

CHUNK_SIZE = 10          # pages per OCR chunk
EMBED_MODEL = "models/gemini-embedding-001"
TOP_K = 7                # paragraphs to retrieve per atom
API_DELAY = 1.0          # seconds between Gemini calls
