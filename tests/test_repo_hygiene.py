"""Guards the 'no data/models/credentials in git' rule."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".zip", ".parquet", ".joblib", ".pkl", ".env"}


def _tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git not available on PATH")
    return [Path(p) for p in out.stdout.splitlines()]


def test_no_forbidden_files_tracked():
    bad = [p for p in _tracked_files() if p.suffix in FORBIDDEN_SUFFIXES or p.parts[0] in {"data", "models", ".venv"}]
    assert not bad, f"Forbidden files tracked: {bad}"


def test_gitignore_covers_data_and_models():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("/data/", "/models/", "*.zip", "*.parquet", "*.joblib", ".venv", ".env"):
        assert pattern in text, f"{pattern} missing from .gitignore"


def test_source_package_named_data_is_not_ignored():
    # regression: an unanchored 'data/' rule once hid src/ednet_risk/data/ from git
    try:
        out = subprocess.run(["git", "check-ignore", "src/ednet_risk/data/schema.py"], cwd=ROOT, capture_output=True)
    except FileNotFoundError:
        pytest.skip("git not available on PATH")
    assert out.returncode == 1, "source package ednet_risk/data is being git-ignored"
    out = subprocess.run(["git", "check-ignore", "data/sample/x.parquet"], cwd=ROOT, capture_output=True)
    assert out.returncode == 0, "root data/ must stay ignored"
