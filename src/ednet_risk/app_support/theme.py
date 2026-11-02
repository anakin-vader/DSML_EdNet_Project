"""Visual system for the dashboard: palette, CSS, and small HTML components.

Palette = the validated categorical slots 1-3 (blue, orange, aqua; all-pairs CVD dE >= 9.2) + neutral gray for baselines.
Aqua is below 3:1 on the light surface, so every chart that uses it also carries direct labels / a table view.
All text passed to the HTML helpers must come from our reports; user-derived strings must go through `esc`.
"""
from __future__ import annotations

import html

import streamlit as st

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
INK, INK2, MUTED, GRID, SURFACE, PLANE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb", "#f9f9f7"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]    # sequential blue 100-700
MODEL_COLOR = {"hist_gb": BLUE, "random_forest": ORANGE, "logreg": AQUA, "recency": GRAY}
MODEL_LABEL = {"hist_gb": "HistGradientBoosting", "random_forest": "Random Forest", "logreg": "Logistic Regression",
               "recency": "Recency baseline", "low_recent_activity": "Low recent activity",
               "always_predict_inactive": "Always predict inactive", "majority_class_predict_active": "Majority class (active)"}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
footer {{ visibility: hidden; }}
.hero {{ background: linear-gradient(120deg, #0d366b 0%, #184f95 55%, #2a78d6 100%); color: #fff; border-radius: 16px;
        padding: 1.7rem 2rem; margin-bottom: 1.2rem; }}
.hero h1 {{ color: #fff; font-size: 2.0rem; line-height: 1.2; margin: 0 0 .35rem 0; padding: 0; font-weight: 700; }}
.hero p {{ color: #dbe8fb; margin: 0; font-size: 1.02rem; max-width: 62rem; }}
.hero .tag {{ color: #aecaf3; font-size: .74rem; font-weight: 600; margin-bottom: .45rem; letter-spacing: .09em; }}
.kpi {{ background: {SURFACE}; border: 1px solid rgba(11,11,11,.10); border-radius: 14px; padding: 1rem 1.15rem; height: 100%; }}
.kpi .l {{ color: {INK2}; font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; font-weight: 600; }}
.kpi .v {{ color: {INK}; font-size: 2.0rem; font-weight: 700; line-height: 1.15; margin-top: .15rem; }}
.kpi .s {{ color: {INK2}; font-size: .85rem; margin-top: .2rem; }}
.kpi.accent {{ border-left: 5px solid {BLUE}; }}
.card {{ background: {SURFACE}; border: 1px solid rgba(11,11,11,.10); border-radius: 14px; padding: 1.1rem 1.3rem; margin-bottom: .8rem; }}
.card h4 {{ margin: 0 0 .4rem 0; font-size: 1.05rem; }}
.card p, .card li {{ color: {INK2}; font-size: .95rem; }}
/* Status labels, not controls: square-ish corners, a leading status dot, no hover/pointer affordance. */
.badge {{ display: inline-flex; align-items: center; gap: .4rem; border-radius: 4px; padding: .12rem .55rem; font-size: .72rem;
         font-weight: 600; letter-spacing: .05em; margin-right: .5rem; vertical-align: middle; border: 1px solid; cursor: default;
         user-select: none; }}
.badge::before {{ content: ""; width: .42rem; height: .42rem; border-radius: 50%; background: currentColor; flex: none; }}
.badge.test {{ background: #e3eefc; color: #184f95; border-color: #9ec5f4; }}
.badge.val {{ background: #f6f9fe; color: #184f95; border-color: #9ec5f4; border-style: dashed; }}
.badge.val::before {{ background: transparent; border: 2px solid currentColor; box-sizing: border-box; }}
.badge.real {{ background: #e3f4ec; color: #006300; border-color: #b6e2cc; }}
.badge.synthetic {{ background: #fff3d1; color: #5a3b00; border-color: #fab219; }}
.badge.frozen {{ background: #eeede8; color: {INK2}; border-color: #c3c2b7; }}
.side-info {{ border-left: 3px solid {BLUE}; padding: .1rem 0 .1rem .7rem; margin: .2rem 0 .6rem 0; }}
.side-info .t {{ font-weight: 700; color: {INK}; font-size: 1rem; line-height: 1.25; }}
.side-info .s {{ color: {INK2}; font-size: .82rem; margin-top: .15rem; }}
.callout {{ border-radius: 12px; padding: .85rem 1.1rem; margin: .5rem 0 1rem 0; font-size: .95rem; border: 1px solid; }}
.callout.info {{ background: #eef5fe; border-color: #b7d3f6; color: #0d366b; }}
.callout.warn {{ background: #fff6e0; border-color: #f2d58b; color: #5a3b00; }}
.callout.bad {{ background: #fdecec; border-color: #f0b4b4; color: #7a1c1c; }}
.section-title {{ font-size: 1.25rem; font-weight: 700; margin: 1.4rem 0 .15rem 0; }}
.section-sub {{ color: {INK2}; margin: 0 0 .7rem 0; font-size: .95rem; }}
.pipeline {{ display: flex; gap: .5rem; flex-wrap: wrap; margin: .4rem 0 1rem 0; }}
.pipeline div {{ flex: 1 1 150px; background: {SURFACE}; border: 1px solid rgba(11,11,11,.10); border-radius: 12px;
                padding: .7rem .9rem; font-size: .88rem; color: {INK2}; }}
.pipeline b {{ display: block; color: {INK}; margin-bottom: .1rem; }}
[data-testid="stSidebar"] {{ background: #f1f0ec; }}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x))


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, tag: str = "") -> None:
    t = f'<div class="tag">{esc(tag)}</div>' if tag else ""
    st.markdown(f'<div class="hero">{t}<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", accent: bool = False) -> None:
    s = f'<div class="s">{esc(sub)}</div>' if sub else ""
    st.markdown(f'<div class="kpi{" accent" if accent else ""}"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>{s}</div>',
                unsafe_allow_html=True)


BADGE_HINT = {"test": "Status label: metrics from the held-out test set, evaluated once", "val": "Status label: metrics from the validation split (used to tune settings)",
              "real": "Status label: computed from the real EdNet data", "frozen": "Status label: the models and thresholds are frozen and are not retrained here",
              "synthetic": "Status label: generated demonstration data"}


def badge(kind: str) -> str:
    text = {"test": "REAL · HELD-OUT TEST", "val": "REAL · VALIDATION", "real": "REAL DATA", "frozen": "FROZEN MODEL",
            "synthetic": "⚠ SYNTHETIC DEMO — NOT A REAL STUDENT"}[kind]
    return f'<span class="badge {kind}" title="{BADGE_HINT[kind]}">{text}</span>'


def badges(*kinds: str) -> None:
    st.markdown("".join(badge(k) for k in kinds), unsafe_allow_html=True)


def sidebar_info(title: str, sub: str) -> None:
    st.markdown(f'<div class="side-info"><div class="t">{esc(title)}</div><div class="s">{esc(sub)}</div></div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info", icon: str = "") -> None:
    st.markdown(f'<div class="callout {kind}">{icon + " " if icon else ""}{text}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="section-title">{esc(title)}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def card(title: str, body_html: str) -> None:
    st.markdown(f'<div class="card"><h4>{esc(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def pipeline(steps: list[tuple[str, str]]) -> None:
    st.markdown('<div class="pipeline">' + "".join(f"<div><b>{esc(a)}</b>{esc(b)}</div>" for a, b in steps) + "</div>", unsafe_allow_html=True)


def setup(title: str, icon: str) -> None:
    """Common page start. set_page_config is a no-op error if called twice, so ignore that."""
    try:
        st.set_page_config(page_title=f"{title} · Student Disengagement Risk", page_icon=icon, layout="wide")
    except Exception:
        pass
    inject()


def fmt_int(n) -> str:
    return f"{int(n):,}"


def pct(x, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def fmt_metric(v, d: int = 3) -> str:
    """A metric to `d` decimals; "N/A" when it does not apply (None, or the NaN pandas turns a missing value into)."""
    return "N/A" if v is None or v != v else f"{v:.{d}f}"
