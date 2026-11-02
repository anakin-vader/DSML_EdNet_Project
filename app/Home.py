"""Dashboard entry point: `.\\tasks.ps1 app` (streamlit run app/Home.py). Routes to the five pages in app/views/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from ednet_risk.app_support import theme  # noqa: E402

st.set_page_config(page_title="Student Disengagement Risk", page_icon="🎓", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/engagement.py", title="Student Engagement Analytics", icon="📊"),
    st.Page("views/models.py", title="Model Comparison", icon="🧪"),
    st.Page("views/fairness.py", title="Fairness & Limitations", icon="⚖️"),
    st.Page("views/predict.py", title="Student Risk Prediction", icon="🎯"),
]
with st.sidebar:
    theme.inject()
    theme.sidebar_info("Student Inactivity Prediction", "7-day activity window · 30-day inactivity horizon")
st.navigation(pages).run()
