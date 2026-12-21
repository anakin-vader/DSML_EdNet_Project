"""Publication safeguards for tracked content, Git history and ignored output paths."""
import json
import subprocess
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(*args, stdin=None, allow_no_match=False):
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True)
    except FileNotFoundError:
        pytest.skip("git is not available on PATH")
    allowed = {0, 1} if allow_no_match else {0}
    assert result.returncode in allowed, f"git {args[0]} failed ({result.returncode})"
    return result.stdout


def _paths(raw):
    return {p.decode("utf-8") for p in raw.split(b"\0") if p}


def _tracked_files():
    return _paths(_git("ls-files", "-z"))


def _ignored(paths):
    request = b"".join(p.encode("utf-8") + b"\0" for p in sorted(paths))
    return _paths(_git("check-ignore", "--no-index", "-z", "--stdin",
                       stdin=request, allow_no_match=True))


def test_no_forbidden_files_tracked():
    # --no-index also catches an accidentally force-added ignored artifact.
    assert not _ignored(_tracked_files()), "A tracked path matches the privacy ignore rules"


def test_no_forbidden_files_in_reachable_history():
    commits = _git("rev-list", "--all").decode("ascii").splitlines()
    historical = set()
    for commit in commits:
        historical.update(_paths(_git("ls-tree", "-r", "--name-only", "-z", commit)))
    assert not _ignored(historical), "A reachable historical path matches the privacy ignore rules"


def test_gitignore_covers_data_models_credentials_and_student_outputs():
    sensitive = {
        "data/full/users.parquet", "models/final/manifest.json", "export/EdNet-KT4.zip",
        "raw.7z", "raw.csv.gz", "students.xlsx", "cache.duckdb", "students.jsonl",
        "outside/model.joblib", "outside/model.pkl", "outside/model.pickle",
        "outside/model.onnx", "outside/model.pt", "outside/model.safetensors",
        "outside/model.keras", "outside/model.h5", "outside/validation.npy",
        "experiments/run/predictions.npz", "experiments/run/new_results.json",
        "reports/run/per_student.json", "reports/run/derived.jsonl",
        "reports/release_verification/verification.json", "reports/tmp/output.json",
        "demo/real_student.csv", "tests/fixtures/student.csv",
        ".env", ".env.production", "config/local.yaml", "config/local.toml",
        ".streamlit/secrets.toml", "config/credentials.json", "config/secrets.yaml",
        "private.key", "private.pem", "private.pfx", "private.p12", "id_rsa",
        "credentials", ".ssh/identity", ".claude/settings.local.json",
    }
    assert _ignored(sensitive) == sensitive


def test_public_paths_and_synthetic_fixture_code_are_not_ignored():
    public = {
        "src/ednet_risk/data/schema.py", "tests/conftest.py", "demo/.gitkeep",
        "reports/.gitkeep", "reports/phase1_full/verification.json",
        "reports/phase4_validation/frozen_final.json", "reports/phase5_test/metrics.json",
        "reports/phase5_test/TEST_EVALUATED.json", "reports/phase6_dashboard/aggregates.json",
        "experiments/phase8a_val_audit/summary_val.json",
        "experiments/phase8b_pace_cv/cv_results.json", "app/Home.py",
    }
    assert not _ignored(public)


def test_commit_metadata_uses_github_noreply_addresses():
    emails = _git("log", "--all", "--format=%ae%x00%ce", "-z").decode().split("\0")
    assert all(email.endswith("@users.noreply.github.com")
               for email in emails if email), "Personal or non-noreply commit email found"


def test_public_json_contains_no_individual_student_record_fields():
    # These fields are appropriate in local rows, never in published summaries.
    prohibited = {
        "user_id", "user_ids", "student_id", "student_ids", "student_name",
        "student_email", "enrollment_number", "roll_number", "email", "phone",
        "student_records", "user_records", "per_student_predictions",
        "y_true", "y_pred", "probabilities", "predictions",
    }

    def keys(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                yield key.casefold()
                yield from keys(nested)
        elif isinstance(value, list):
            for nested in value:
                yield from keys(nested)

    paths = sorted(PurePosixPath(p) for p in _tracked_files()
                   if p.startswith(("reports/", "experiments/")) and p.endswith(".json"))
    for path in paths:
        payload = json.loads((ROOT / path).read_text(encoding="utf-8"))
        assert not prohibited.intersection(keys(payload)), f"Individual record field in {path}"
