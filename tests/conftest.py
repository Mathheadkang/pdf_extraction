"""Shared test helpers.

pipeline/pipeline.py and pdf_atomization/atomize.py both do a bare `import config`,
and pipeline/config.py / pdf_atomization/config.py are unrelated modules that would
collide under the single sys.modules["config"] key if imported naively in the same
pytest process. load_isolated() loads a module fresh with a specific `config` module
injected for the duration of the import, then restores sys.modules afterward.
"""

import importlib.util
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_isolated(module_name: str, module_path: Path, config_path: Path):
    """Import `module_path` under `module_name`, with `config_path` as its `config`."""
    saved_config = sys.modules.pop("config", None)
    saved_module = sys.modules.pop(module_name, None)
    try:
        sys.modules["config"] = _load_from_path("config", config_path)
        return _load_from_path(module_name, module_path)
    finally:
        sys.modules.pop("config", None)
        if saved_config is not None:
            sys.modules["config"] = saved_config
        if saved_module is not None:
            sys.modules[module_name] = saved_module
