"""Frontend cleanup: no course label or question-style subtitle, status badges read as labels, and the evaluation-set
selector always keeps exactly one set selected and swaps saved numbers without recomputing anything."""
from __future__ import annotations

import json

import pytest
from streamlit.testing.v1 import AppTest

from ednet_risk.app_support import theme
from ednet_risk.config import PROJECT_ROOT

APP = PROJECT_ROOT / "app"
TEST_SET, VAL_SET = "Held-out test (final)", "Validation (used to pick settings)"


def _text(at) -> str:
    return " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)


def _models():
    at = AppTest.from_file(str(APP / "views" / "models.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_overview_header_and_sidebar_are_clean():
    home = AppTest.from_file(str(APP / "Home.py"), default_timeout=180).run()
    assert not home.exception
    t = _text(home)
    assert "Early Student Disengagement Risk Prediction" in t
    assert "Predict future student inactivity using early learning behaviour and machine learning." in t
    assert "Student Inactivity Prediction" in t and "7-day activity window · 30-day inactivity horizon" in t
    for gone in ("END-SEMESTER", "DS & ML", "Early disengagement risk", "Can a student's first week"):
        assert gone not in t, gone


def test_status_badges_are_labels_not_buttons():
    html = theme.badge("test") + theme.badge("frozen")
    assert "<button" not in html and "role=" not in html and "href" not in html and "Status label" in html
    assert "cursor: default" in theme.CSS and "border-radius: 4px" in theme.CSS


def test_evaluation_selector_swaps_saved_numbers_and_labels():
    saved_test = json.loads((PROJECT_ROOT / "reports" / "phase5_test" / "metrics.json").read_text(encoding="utf-8"))
    at = _models()
    t = _text(at)
    assert "REAL · HELD-OUT TEST" in t and "FROZEN MODEL" in t and at.segmented_control[0].value == TEST_SET
    assert str(at.dataframe[0].value["PR-AUC"].iloc[0]) == f"{saved_test['results']['hist_gb']['pr_auc']:.3f}"
    test_table = at.dataframe[0].value.copy()

    at.segmented_control[0].set_value(VAL_SET).run()
    t = _text(at)
    assert not at.exception and "REAL · VALIDATION" in t and at.segmented_control[0].value == VAL_SET
    assert not at.dataframe[0].value.equals(test_table)                       # a different saved report, not a re-render of the test one

    at.segmented_control[0].set_value(TEST_SET).run()
    assert at.segmented_control[0].value == TEST_SET and at.dataframe[0].value.equals(test_table)


@pytest.mark.parametrize("start", [TEST_SET, VAL_SET])
def test_clicking_the_active_segment_keeps_it_selected(start):
    at = _models()
    at.segmented_control[0].set_value(start).run()
    at.segmented_control[0].set_value(None).run()                              # what a click on the highlighted segment sends
    assert not at.exception and at.segmented_control[0].value == start
    assert at.dataframe[0].value.equals(_models().dataframe[0].value) == (start == TEST_SET)   # the table still matches the chosen set
