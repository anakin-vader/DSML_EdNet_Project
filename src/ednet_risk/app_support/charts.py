"""Plotly figure builders. One look everywhere: thin marks, recessive grid, direct labels, hover text on every mark,
model colour fixed by identity (blue = HistGradientBoosting, orange = Random Forest, aqua = Logistic Regression, gray = baselines)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .theme import AQUA, BLUE, FONT, GRAY, GRID, INK, INK2, MODEL_COLOR, MODEL_LABEL, MUTED, ORANGE, SEQ, SURFACE


def finish(fig: go.Figure, height: int = 360, xtitle: str | None = None, ytitle: str | None = None, legend: bool = True,
           yfmt: str | None = None, xfmt: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), font=dict(family=FONT, size=13, color=INK2),
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, showlegend=legend, hoverlabel=dict(font_family=FONT, bgcolor="#fff"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)), bargap=0.25)
    fig.update_xaxes(title=xtitle, showgrid=False, linecolor="#c3c2b7", ticks="outside", tickcolor="#c3c2b7", tickformat=xfmt, automargin=True)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False, tickformat=yfmt, automargin=True)
    return fig


def bars(labels, values, color=BLUE, ytitle="Students", text=None, height=340, hover="%{x}: %{y:,}", yfmt=",", xtitle=None, customdata=None):
    fig = go.Figure(go.Bar(x=labels, y=values, marker=dict(color=color, cornerradius=4), text=text, textposition="outside" if text else "none",
                           hovertemplate=hover + "<extra></extra>", customdata=customdata, cliponaxis=False))
    fig = finish(fig, height, xtitle, ytitle, legend=False, yfmt=yfmt)
    fig.update_xaxes(type="category")      # bin labels like "1", "2", "4-5" must not be auto-typed as numbers (that drops the text bins)
    return fig


def rate_bars(rows, xtitle, height=330):
    """Inactive rate per bin with the bin size in the hover and the percentage as a direct label."""
    x = [r["bin"] for r in rows]
    y = [r["inactive_rate"] for r in rows]
    fig = go.Figure(go.Bar(x=x, y=y, marker=dict(color=BLUE, cornerradius=4), text=[f"{100 * v:.0f}%" if v is not None else "" for v in y],
                           textposition="outside", cliponaxis=False, customdata=[r["users"] for r in rows],
                           hovertemplate="%{x}<br>Future-inactive: %{y:.1%}<br>Students: %{customdata:,}<extra></extra>"))
    fig.update_yaxes(range=[0, 1])
    fig = finish(fig, height, xtitle, "Share future-inactive", legend=False, yfmt=".0%")
    fig.update_xaxes(type="category")
    return fig


def funnel(steps):
    labels, values = [s[0] for s in steps][::-1], [s[1] for s in steps][::-1]      # plotly draws the first category at the bottom
    ramp = [SEQ[2], SEQ[3], SEQ[4], SEQ[5]][: len(steps)]                           # light (all students) -> dark (final cohort)
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker=dict(color=ramp[::-1], cornerradius=4),
                           text=[f"{v:,}" for v in values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:,} students<extra></extra>"))
    fig.update_xaxes(range=[0, max(values) * 1.18])
    return finish(fig, 270, None, None, legend=False, xfmt=",")


def class_split(pos, neg):
    tot = pos + neg
    fig = go.Figure()
    fig.add_bar(y=[""], x=[neg], orientation="h", name="Active in the next 30 days", marker=dict(color=AQUA), text=[f"{neg:,} ({100 * neg / tot:.1f}%)"],
                textposition="inside", insidetextfont=dict(color="#fff"), hovertemplate="Active: %{x:,}<extra></extra>")
    fig.add_bar(y=[""], x=[pos], orientation="h", name="Future-inactive (label = 1)", marker=dict(color=ORANGE), text=[f"{pos:,} ({100 * pos / tot:.1f}%)"],
                textposition="inside", insidetextfont=dict(color="#fff"), hovertemplate="Future-inactive: %{x:,}<extra></extra>")
    fig.update_layout(barmode="stack")
    finish(fig, 140, legend=True, xfmt=",")
    fig.update_yaxes(showticklabels=False, gridcolor="rgba(0,0,0,0)")
    return fig


def metric_bars(rows: dict, metric: str, order: list[str], ytitle: str, height=340, floor: float | None = None):
    labels = [MODEL_LABEL[k] for k in order]
    vals = [rows[k][metric] for k in order]
    colors = [MODEL_COLOR.get(k, GRAY) for k in order]
    fig = go.Figure(go.Bar(x=labels, y=vals, name=ytitle, showlegend=False, marker=dict(color=colors, cornerradius=4),   # no "trace 0" legend entry
                           text=[f"{v:.3f}" for v in vals], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}<br>" + ytitle + ": %{y:.3f}<extra></extra>"))
    if floor is not None:                       # a legend entry instead of an in-plot label, which collided with the bars
        fig.add_trace(go.Scatter(x=labels, y=[floor] * len(labels), mode="lines", name=f"No-skill level (prevalence {floor:.3f})",
                                 line=dict(color=MUTED, dash="dot", width=2), hoverinfo="skip"))
    fig.update_yaxes(range=[0, 1.0])
    return finish(fig, height, None, ytitle, legend=floor is not None)


def delta_forest(boot: dict, metric: str, title_ref: str, order: list[str]):
    """Mean difference vs the reference with 95% bootstrap interval; zero line = no difference."""
    fig = go.Figure()
    for k in order:
        d = boot[k][metric]
        fig.add_trace(go.Scatter(x=[d["mean_delta"]], y=[MODEL_LABEL.get(k, k)], mode="markers+text", name=MODEL_LABEL.get(k, k),
                                 marker=dict(size=11, color=MODEL_COLOR.get(k, BLUE), line=dict(color=SURFACE, width=2)),
                                 error_x=dict(type="data", symmetric=False, array=[d["ci95"][1] - d["mean_delta"]], arrayminus=[d["mean_delta"] - d["ci95"][0]],
                                              color=MODEL_COLOR.get(k, BLUE), thickness=2),
                                 text=[f"{d['mean_delta']:+.3f}"], textposition="top center", textfont=dict(color=INK),
                                 hovertemplate=f"{MODEL_LABEL.get(k, k)}<br>Δ {d['mean_delta']:+.4f}<br>95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1.5))
    fig = finish(fig, 150 + 70 * len(order), f"Difference vs {title_ref} (95% bootstrap interval)", None, legend=False, xfmt="+.2f")
    fig.update_yaxes(type="category", range=[-0.7, len(order) - 1 + 0.9], gridcolor="rgba(0,0,0,0)")   # headroom so value labels are not clipped
    return fig


def confusion(cm: dict, title: str, color: str = BLUE):
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    row_tot = [sum(z[0]), sum(z[1])]
    text = [[f"{z[i][j]:,}<br>{100 * z[i][j] / row_tot[i]:.0f}% of row" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=[[z[i][j] / row_tot[i] for j in range(2)] for i in range(2)], x=["Predicted active", "Predicted inactive"],
                               y=["Truly active", "Truly inactive"], text=text, texttemplate="%{text}", colorscale=[[0, SEQ[0]], [1, SEQ[5]]], zmin=0, zmax=1,
                               showscale=False, hovertemplate="%{y} / %{x}<br>%{text}<extra></extra>", xgap=3, ygap=3,
                               textfont=dict(size=13)))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(side="bottom")
    finish(fig, 280, legend=False)
    fig.update_layout(title=dict(text=title, font=dict(size=14, color=INK), x=0), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def reliability(rel: dict[str, list[dict]]):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(color=MUTED, dash="dot", width=1.5), hoverinfo="skip"))
    for k, bins in rel.items():
        fig.add_trace(go.Scatter(x=[b["mean_predicted"] for b in bins], y=[b["observed_rate"] for b in bins], mode="lines+markers", name=MODEL_LABEL[k],
                                 line=dict(color=MODEL_COLOR[k], width=2), marker=dict(size=8, color=MODEL_COLOR[k], line=dict(color=SURFACE, width=2)),
                                 customdata=[b["n"] for b in bins],
                                 hovertemplate=MODEL_LABEL[k] + "<br>Predicted %{x:.2f}<br>Observed %{y:.2f}<br>Students in bin: %{customdata:,}<extra></extra>"))
    return finish(fig, 380, "Mean predicted probability of future inactivity", "Observed share future-inactive", xfmt=".1f", yfmt=".1f")


def tradeoff(rows: list[dict], frozen_flag_rate: float | None = None):
    x = [r["predicted_positive_rate"] for r in rows]
    fig = go.Figure()
    for key, name, color in (("precision", "Precision", BLUE), ("recall", "Recall", ORANGE), ("f1", "F1", AQUA)):
        fig.add_trace(go.Scatter(x=x, y=[r[key] for r in rows], mode="lines+markers", name=name, line=dict(color=color, width=2),
                                 marker=dict(size=7, color=color, line=dict(color=SURFACE, width=2)),
                                 hovertemplate="Flag top %{x:.0%} of students<br>" + name + " %{y:.3f}<extra></extra>"))
    if frozen_flag_rate is not None:
        fig.add_vline(x=frozen_flag_rate, line=dict(color=INK2, dash="dash", width=1.5), annotation_text=f"frozen threshold flags {100 * frozen_flag_rate:.0f}%",
                      annotation_position="top", annotation_font_color=INK2)
    fig.update_yaxes(range=[0, 1.02])
    return finish(fig, 380, "Share of students flagged as at-risk", None, xfmt=".0%")


def curves(curve_data: dict, kind: str, models: list[str]):
    fig = go.Figure()
    if kind == "pr":
        for k in models:
            c = curve_data[k]["pr"]
            fig.add_trace(go.Scatter(x=c["recall"], y=c["precision"], mode="lines", name=MODEL_LABEL[k], line=dict(color=MODEL_COLOR[k], width=2.2),
                                     hovertemplate=MODEL_LABEL[k] + "<br>Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>"))
        fig.add_hline(y=curve_data["prevalence"], line=dict(color=MUTED, dash="dot", width=1.5), annotation_text="no-skill (prevalence)",
                      annotation_position="bottom left", annotation_font_color=INK2)
        fig.update_yaxes(range=[0.3, 1.0])
        return finish(fig, 380, "Recall", "Precision", xfmt=".1f", yfmt=".1f")
    for k in models:
        c = curve_data[k]["roc"]
        fig.add_trace(go.Scatter(x=c["fpr"], y=c["tpr"], mode="lines", name=MODEL_LABEL[k], line=dict(color=MODEL_COLOR[k], width=2.2),
                                 hovertemplate=MODEL_LABEL[k] + "<br>False-positive rate %{x:.2f}<br>True-positive rate %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="No skill", line=dict(color=MUTED, dash="dot", width=1.5), hoverinfo="skip"))
    return finish(fig, 380, "False-positive rate", "True-positive rate", xfmt=".1f", yfmt=".1f")


def grouped(categories, series: dict[str, list[float]], colors: dict[str, str], ytitle: str, height=340, fmt=".2f", yrange=(0, 1.05)):
    fig = go.Figure()
    for name, vals in series.items():
        fig.add_bar(x=categories, y=vals, name=name, marker=dict(color=colors[name], cornerradius=4), text=[format(v, fmt) for v in vals],
                    textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>" + name + ": %{y:" + fmt + "}<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=list(yrange))
    fig = finish(fig, height, None, ytitle)
    fig.update_xaxes(type="category")
    return fig


def distribution(edges, active, inactive):
    mid = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    fig = go.Figure()
    fig.add_bar(x=mid, y=active, name="Still active (label 0)", marker=dict(color=AQUA), opacity=0.9, hovertemplate="%{x:.2f} d since last event<br>%{y:,} students<extra></extra>")
    fig.add_bar(x=mid, y=inactive, name="Future-inactive (label 1)", marker=dict(color=ORANGE), opacity=0.9, hovertemplate="%{x:.2f} d since last event<br>%{y:,} students<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.1)
    return finish(fig, 340, "Days between the last event and the end of day 7", "Students", yfmt=",")


def daily_activity(counts: list[int], color=BLUE):
    labels = [f"Day {i}" for i in range(len(counts))]
    fig = go.Figure(go.Bar(x=labels, y=counts, marker=dict(color=color, cornerradius=4), text=[str(c) if c else "" for c in counts], textposition="outside",
                           cliponaxis=False, hovertemplate="%{x}: %{y} learning events<extra></extra>"))
    return finish(fig, 280, "Day since first event", "Learning events", legend=False)


def probability_bar(results: dict, labels: dict):
    """Probability per model vs its own frozen threshold (marker)."""
    ks = list(results)
    fig = go.Figure()
    fig.add_bar(y=[labels[k] for k in ks], x=[results[k]["p_inactive"] for k in ks], orientation="h",
                marker=dict(color=[MODEL_COLOR[k] for k in ks], cornerradius=4), text=[f"{100 * results[k]['p_inactive']:.0f}%" for k in ks],
                textposition="outside", cliponaxis=False, name="Predicted probability",
                hovertemplate="%{y}<br>P(future inactive) = %{x:.3f}<extra></extra>")
    fig.add_trace(go.Scatter(y=[labels[k] for k in ks], x=[results[k]["threshold"] for k in ks], mode="markers", name="Frozen decision threshold",
                             marker=dict(symbol="line-ns", size=26, line=dict(color=INK, width=3)),
                             hovertemplate="%{y}<br>frozen threshold = %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.12])
    fig.update_yaxes(autorange="reversed")
    return finish(fig, 90 + 62 * len(ks), "Predicted probability of future inactivity", None, xfmt=".0%")
