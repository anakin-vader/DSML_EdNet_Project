"""Streamlit-cached access to reports and frozen models. Uploaded student data is deliberately NOT cached anywhere."""
from __future__ import annotations

import streamlit as st

from .inference import ModelsUnavailable, load_models
from .reports import ReportMissing, load_report, overview_numbers, validation_table


@st.cache_data(show_spinner=False)
def report(key: str) -> dict:
    return load_report(key)


@st.cache_data(show_spinner=False)
def overview() -> dict:
    return overview_numbers()


@st.cache_data(show_spinner=False)
def validation() -> dict:
    return validation_table()


@st.cache_resource(show_spinner="Loading the frozen models…")
def frozen_models() -> dict:
    return load_models()


def need(fn, *args):
    """Call a loader; on a missing report show what to do and stop the page instead of showing wrong numbers."""
    try:
        return fn(*args)
    except ReportMissing as e:
        st.error(f"Required report is missing: {e}")
        st.stop()
