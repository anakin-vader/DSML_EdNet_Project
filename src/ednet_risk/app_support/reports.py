"""Read the saved, genuine reports the dashboard displays. Nothing here computes a model result; a missing file raises
`ReportMissing` so the page can say what to run, instead of showing a made-up number."""
from __future__ import annotations

import json

from ..config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
FILES = {
    "verification": "phase1_full/verification.json",         # full-archive integrity / distributions
    "cohort_grid": "phase2_full/pilot.json",                 # K/H grid, funnel, recency baselines
    "features": "phase3_features/summary.json",
    "validation": "phase4_validation/metrics.json",          # 72-feature models (reference) on validation
    "frozen_final": "phase4_validation/frozen_final.json",   # primary decision, thresholds, hashes
    "ablation": "phase4a_payment_ablation/metrics.json",     # payment ablation (validation)
    "test": "phase5_test/metrics.json",                      # held-out test, evaluated once
    "aggregates": "phase6_dashboard/aggregates.json",        # population / cohort tables + validation curves
}
MODELS = ("hist_gb", "random_forest", "logreg")
VARIANT_B = "B_payment_events_removed"


class ReportMissing(RuntimeError):
    pass


def load_report(key: str) -> dict:
    path = REPORTS / FILES[key]
    if not path.exists():
        raise ReportMissing(f"{FILES[key]} not found. Generate it with the pipeline step described in HANDOFF.md.")
    return json.loads(path.read_text(encoding="utf-8"))


def primary_grid_row(grid: dict, cohort: str = "two_active_days", K: int = 7, H: int = 30) -> dict:
    return next(c for c in grid["configs"] if (c["K"], c["H"], c["cohort"]) == (K, H, cohort))


def overview_numbers() -> dict:
    v, g = load_report("verification"), load_report("cohort_grid")
    p, s = primary_grid_row(g), primary_grid_row(g, "all_eligible")
    f = p["funnel"]
    steps = [("All students", f["users_with_events"]),
             ("≥ 5 events in first 7 days", f["users_with_events"] - f["excluded_min_events"]),
             ("… and ≥ 2 active days", f["users_with_events"] - f["excluded_min_events"] - f["excluded_single_active_day"]),
             ("… with 30-day follow-up (primary cohort)", f["eligible"])]
    return {"students": v["counts"]["users"], "events": v["counts"]["events_raw"], "duplicates": v["counts"]["duplicate_rows"],
            "primary": f["eligible"], "positives": p["positives"], "negatives": p["negatives"],
            "prevalence": p["positives"] / f["eligible"], "funnel": steps, "secondary": s["funnel"]["eligible"],
            "secondary_prevalence": s["positives"] / s["funnel"]["eligible"], "reactivation": p["reactivation_after_horizon_pct"],
            "data_end": g["clock"]["global_max_ts_utc"][:10], "first_event_range": g["clock"]["first_event_date_range"],
            "action_types": len(v["vocab"]["action_type"])}


def validation_table() -> dict:
    """Payment-free models on validation (variant B) and the recency baseline measured on learning events."""
    a = load_report("ablation")["results_validation"]
    out = {m: a[f"{m}__{VARIANT_B}"] for m in MODELS}
    out["recency"] = a["recency_B"]
    return out
