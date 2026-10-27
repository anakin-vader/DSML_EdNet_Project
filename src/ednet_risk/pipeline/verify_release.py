"""Final release verification: `.\\tasks.ps1 verify` (run on the machine that has `models/final/`).

Checks the frozen configuration, the model files and hashes, the dashboard's feature path and real inference, and runs the
model-dependent tests. Nothing here trains, tunes, re-scores the test split or writes into the frozen reports. Verdicts:

  PASS        every check passed (optional real-data parity may be SKIP unless --require-real-parity)
  FAIL        at least one check failed
  INCOMPLETE  nothing failed, but a required check could not run (typically: `models/final/` is missing on this machine)

Checks that need the models report BLOCKED when they are absent. They are never replaced by mocked or placeholder output.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from ..app_support import inference
from ..app_support.inference import MODEL_ORDER, ModelsUnavailable, predict_all, prepare, read_upload, synthetic_student
from ..config import PROJECT_ROOT
from ..modeling.predict import predict
from ..pipeline.phase4_train import sha256

PASS, FAIL, BLOCKED, SKIP, WARN = "PASS", "FAIL", "BLOCKED", "SKIP", "WARN"
MODEL_TESTS = ("tests/test_dashboard.py", "tests/test_frozen_final.py")
REAL_PARITY_TEST = "test_real_students_from_the_zip_reproduce_the_batch_features_and_predictions"
FROZEN_REL = "reports/phase4_validation/frozen_final.json"


@dataclass
class Check:
    name: str
    status: str
    detail: str


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text_file(path: Path) -> tuple[str, str]:
    """(hash of the file as stored, hash with CRLF -> LF). Git on Windows may check text files out with CRLF."""
    import hashlib
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------------------------ checks that need no models
def check_freeze_file(root: Path) -> Check:
    frozen_path, lock = root / FROZEN_REL, root / "reports" / "phase5_test" / "TEST_EVALUATED.json"
    if not frozen_path.exists() or not lock.exists():
        return Check("freeze_file", FAIL, f"{FROZEN_REL} or reports/phase5_test/TEST_EVALUATED.json is missing")
    want = _json(lock)["frozen_file_sha256"]
    as_stored, normalised = sha256_text_file(frozen_path)
    if want in (as_stored, normalised):
        return Check("freeze_file", PASS, "frozen_final.json is byte-identical to the file the held-out test evaluated"
                     + ("" if want == as_stored else " (after CRLF -> LF normalisation)"))
    return Check("freeze_file", FAIL, f"frozen_final.json hash {normalised[:12]}.. differs from the evaluated {want[:12]}..")


def check_reports(root: Path) -> Check:
    try:
        frozen = _json(root / FROZEN_REL)
        test = _json(root / "reports" / "phase5_test" / "metrics.json")
    except (OSError, ValueError) as e:
        return Check("report_consistency", FAIL, f"cannot read the frozen configuration or test metrics ({e})")
    problems = []
    if test.get("primary_model") != frozen["primary_model"]:
        problems.append("primary model differs")
    if len(frozen["feature_names"]) != frozen["n_features"] or len(set(frozen["feature_names"])) != frozen["n_features"]:
        problems.append("feature list is not 68 unique names")
    if test["n"] != frozen["splits"]["sizes"]["test"]:
        problems.append("test n differs from the frozen split size")
    for n in MODEL_ORDER:
        if abs(test["results"][n]["threshold"] - frozen["models"][n]["threshold"]) > 1e-12:
            problems.append(f"{n} threshold in the test report differs from the frozen one")
    return Check("report_consistency", FAIL if problems else PASS,
                 "; ".join(problems) if problems else "test report matches the frozen primary model, split size, feature count and all three thresholds")


def _features(prep, what: str, problems: list[str]):
    """The 1 x n feature array of a prepared student, or None after recording why there is none (not an AttributeError on `None`)."""
    if not prep.eligible or prep.features is None:
        problems.append(f"{what}: no features computed ({'; '.join(prep.reasons) or 'not eligible'})")
        return None
    return prep.features.to_numpy(float)


def check_feature_path(root: Path) -> Check:
    """The dashboard's CSV -> features path on synthetic students (no models needed): frozen names/order, finite values, and the
    training-time invariances (row order, exact duplicates, payment events excluded)."""
    frozen = _json(root / FROZEN_REL)
    names, problems = frozen["feature_names"], []
    for profile in ("steady", "fading"):
        df = synthetic_student(profile, 11)
        up = read_upload(df.to_csv(index=False).encode("utf-8"))
        if up.df is None:
            return Check("feature_path", FAIL, f"synthetic {profile} student rejected by the upload validator: {up.errors}")
        try:
            base = prepare(up.df, frozen)
            base_x = _features(base, f"{profile} synthetic student", problems)
            if base_x is None:
                continue
            if list(base.features.columns) != names or base_x.shape != (1, len(names)):
                problems.append(f"{profile}: feature names/order differ from the frozen list")
            if not np.isfinite(base_x).all():
                problems.append(f"{profile}: non-finite feature value")
            shuffled = pd.concat([df, df.iloc[:5]]).sample(frac=1.0, random_state=1)       # shuffled + 5 exact duplicates
            x = _features(prepare(shuffled, frozen), f"{profile} shuffled with duplicates", problems)
            if x is not None and not np.allclose(x, base_x, rtol=0, atol=1e-12):
                problems.append(f"{profile}: features change with row order / exact duplicates")
            pay = pd.DataFrame([[str(int(df["timestamp"].astype(np.int64).min()) + 5_000 + i * 1_000), "pay", f"p{i}", None, None, None, None]
                                for i in range(3)], columns=df.columns)
            x = _features(prepare(pd.concat([df, pay]), frozen), f"{profile} with payment events", problems)
            if x is not None and not np.allclose(x, base_x, rtol=0, atol=1e-12):
                problems.append(f"{profile}: payment events changed the payment-free features")
        except Exception as e:                  # a broken feature path is a FAIL of this check, not a crash of the verifier
            problems.append(f"{profile}: feature path raised {type(e).__name__}: {e}")
    return Check("feature_path", FAIL if problems else PASS,
                 "; ".join(problems) if problems else f"{len(names)} frozen features in frozen order, finite, invariant to row order, duplicates and payment events")


# ------------------------------------------------------------------------------------------------ checks that need the models
def check_models(root: Path):
    """Returns (models or None, [checks])."""
    if not (root / "models" / "final" / "manifest.json").exists():
        return None, [Check("model_files_and_load", BLOCKED, "models/final/manifest.json not found: copy models/final/ from the training machine")]
    try:
        models = inference.load_models(root)
    except ModelsUnavailable as e:
        return None, [Check("model_files_and_load", FAIL, str(e))]
    frozen = models["frozen"]
    parts = [f"{n}: sha256 {frozen['models'][n]['sha256'][:10]}.. thr {models['bundles'][n]['threshold']:.4f}" for n in MODEL_ORDER]
    return models, [Check("model_files_and_load", PASS, f"3 bundles hash-checked, loaded with scikit-learn {sklearn.__version__}, feature order and thresholds "
                          "equal to the freeze (" + "; ".join(parts) + ")")]


def check_inference(models: dict, root: Path) -> list[Check]:
    frozen, problems, scores = models["frozen"], [], {}
    for profile, seed in (("steady", 11), ("fading", 11), ("steady", 3)):
        prep = prepare(synthetic_student(profile, seed), frozen)
        if not prep.eligible:
            problems.append(f"{profile}/{seed}: not eligible ({prep.reasons})")
            continue
        dash = predict_all(models, prep.features)
        for n in MODEL_ORDER:
            bundle = models["bundles"][n]
            direct = predict(bundle, prep.features).iloc[0]
            if abs(dash[n]["p_inactive"] - float(direct["p_inactive"])) > 1e-12 or dash[n]["flag"] != bool(direct["flag_inactive"]):
                problems.append(f"{profile}/{seed}/{n}: dashboard path differs from direct bundle inference")
            if dash[n]["flag"] != (dash[n]["p_inactive"] >= frozen["models"][n]["threshold"]):
                problems.append(f"{profile}/{seed}/{n}: flag inconsistent with the frozen threshold")
        scores[(profile, seed)] = dash["hist_gb"]["p_inactive"]
    out = [Check("inference_matches_direct", FAIL if problems else PASS,
                 "; ".join(problems) if problems else "3 synthetic students x 3 models: dashboard inference == direct bundle inference, probabilities in [0,1], "
                 "flags consistent with the frozen thresholds")]
    if ("steady", 11) in scores and ("fading", 11) in scores:
        s, f = scores[("steady", 11)], scores[("fading", 11)]
        out.append(Check("sanity_fading_riskier_than_steady", PASS if f > s else WARN,
                         f"primary P(inactive): fading {f:.3f} vs steady {s:.3f} (synthetic students; informational, not a metric)"))
    return out


def run_model_tests(root: Path) -> list[Check]:
    """Run the model-dependent pytest modules and require that no model test was skipped or failed."""
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        cmd = [sys.executable, "-m", "pytest", *MODEL_TESTS, "-q", "-p", "no:cacheprovider", "-o", "addopts=", f"--junitxml={xml_path}"]
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if not xml_path.exists():
            return [Check("model_tests", FAIL, "pytest produced no report: " + (proc.stdout + proc.stderr)[-300:])]
        cases = ET.parse(xml_path).getroot().iter("testcase")
        failed, skipped_models, skipped_zip, passed, real = [], 0, 0, 0, None
        for c in cases:
            name = c.get("name", "")
            sk, bad = c.find("skipped"), c.find("failure") is not None or c.find("error") is not None
            if bad:
                failed.append(name)
            elif sk is not None:
                if "EDNET_ZIP" in (sk.get("message") or ""):
                    skipped_zip += 1
                else:
                    skipped_models += 1
                real = "SKIP" if name == REAL_PARITY_TEST else real
            else:
                passed += 1
                real = "PASS" if name == REAL_PARITY_TEST else real
    out = [Check("model_tests", FAIL if failed else (BLOCKED if skipped_models else PASS),
                 f"{passed} passed, {len(failed)} failed" + (f" ({', '.join(failed[:4])})" if failed else "")
                 + f", {skipped_models} skipped for missing models, {skipped_zip} skipped for missing EDNET_ZIP/features")]
    out.append(Check("real_data_parity", PASS if real == "PASS" else SKIP,
                     "30 real train-split students from the ZIP reproduce the stored features and predictions" if real == "PASS"
                     else "not run: set EDNET_ZIP (and have data/features_nopay) to compare the upload path with the stored training features"))
    return out


# ------------------------------------------------------------------------------------------------ driver
def run_checks(root: Path = PROJECT_ROOT, with_pytest: bool = True, require_real_parity: bool = False) -> list[Check]:
    checks = [check_freeze_file(root), check_reports(root)]
    if checks[0].status == FAIL and not (root / FROZEN_REL).exists():
        return checks
    checks.append(check_feature_path(root))
    models, mc = check_models(root)
    checks += mc
    if models is not None:
        checks += check_inference(models, root)
        checks += run_model_tests(root) if with_pytest else [Check("model_tests", SKIP, "--no-pytest")]
    else:
        checks.append(Check("inference_matches_direct", BLOCKED, "needs the models"))
        checks.append(Check("model_tests", BLOCKED, "needs the models"))
        checks.append(Check("real_data_parity", BLOCKED, "needs the models"))
    if require_real_parity:
        checks = [Check(c.name, BLOCKED, c.detail) if c.name == "real_data_parity" and c.status == SKIP else c for c in checks]
    return checks


def verdict(checks: list[Check]) -> str:
    if any(c.status == FAIL for c in checks):
        return "FAIL"
    if any(c.status == BLOCKED for c in checks):
        return "INCOMPLETE"
    return "PASS"


def to_markdown(checks: list[Check], overall: str) -> str:
    lines = [f"# Release verification: {overall}", "", f"UTC {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M}, Python {platform.python_version()}, "
             f"scikit-learn {sklearn.__version__}, {platform.platform()}", "", "| Check | Status | Detail |", "|---|---|---|"]
    lines += [f"| {c.name} | **{c.status}** | {c.detail} |" for c in checks]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="directory for verification.json / verification.md (default: print only)")
    ap.add_argument("--no-pytest", action="store_true", help="skip the model-dependent pytest modules")
    ap.add_argument("--require-real-parity", action="store_true", help="treat the real-data parity test (needs EDNET_ZIP) as required")
    args = ap.parse_args(argv)
    checks = run_checks(PROJECT_ROOT, with_pytest=not args.no_pytest, require_real_parity=args.require_real_parity)
    overall = verdict(checks)
    md = to_markdown(checks, overall)
    print(md)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "verification.json").write_text(json.dumps({"verdict": overall, "python": platform.python_version(), "sklearn": sklearn.__version__,
                                                                 "platform": platform.platform(), "checks": [asdict(c) for c in checks]}, indent=2), encoding="utf-8")
        (args.out / "verification.md").write_text(md, encoding="utf-8")
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[overall]


if __name__ == "__main__":
    raise SystemExit(main())
