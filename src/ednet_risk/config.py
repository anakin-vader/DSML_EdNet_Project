"""Configuration loading. Paths come from environment variables so the code is portable."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"


def load_config(path: Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def zip_path() -> Path:
    """Location of EdNet-KT4.zip on this machine (from EDNET_ZIP)."""
    value = os.environ.get("EDNET_ZIP")
    if not value:
        raise RuntimeError("Set the EDNET_ZIP environment variable to the EdNet-KT4.zip path.")
    return Path(value)


def data_dir() -> Path:
    return Path(os.environ.get("EDNET_DATA_DIR", PROJECT_ROOT / "data"))
