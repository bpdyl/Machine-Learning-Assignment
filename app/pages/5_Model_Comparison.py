"""Page 5 - Model Comparison.

Renders the comparative analysis from `outputs/metrics/comparative_analysis.json`
(NB 06). Three sections, one per pipeline stage. The chosen model is highlighted
in green; alternatives sit alongside for context. No retraining; pure read-only.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import APP_TITLE, PAGE_ICON, QUADRANT_COLOURS
from helpers import load_comparative_analysis

st.set_page_config(page_title="Model Comparison · " + APP_TITLE,
                   page_icon=PAGE_ICON, layout="wide")
st.title("Model Comparison")
st.caption(
    "Why we chose Ridge, K-Means and Random Forest at each stage. "
    "Numbers come from `outputs/metrics/comparative_analysis.json` (NB 06). "
    "Each candidate runs the same `RandomizedSearchCV` budget and is "
    "evaluated on the same locked test partition as the rest of the pipeline."
)

ca = load_comparative_analysis()
selected = ca.get("selected", {})
rationale = ca.get("selection_rationale", {})


def _highlight_chosen(df: pd.DataFrame, chosen: str | None) -> pd.io.formats.style.Styler:
    """Highlight the chosen model row in green."""
    def row_style(row):
        is_chosen = row.iloc[0] == chosen
        return [
            "background-color: #dcfce7; font-weight: 700;" if is_chosen
            else ""
        ] * len(row)
    return df.style.apply(row_style, axis=1)


# ---------------------------------------------------------------------------
# Stage 1 - Demand forecasting
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Stage 1 - Demand forecasting (regression)")
st.caption(
    "Six course-catalogue regressors trained on the same dense-pair "
    "residual target as NB 02. Lift = RMSE reduction vs the per-pair-mean "
    "baseline. Excluded: SVR (intractable at 24K dense rows with a fair search budget)."
)

s1 = ca.get("stage1", {})
chosen_s1 = selected.get("stage1", "Ridge")

s1_rows = []
for name, m in s1.items():
    if name.startswith("_"):
        continue
    s1_rows.append({
        "Model": name,
        "RMSE (dense test)": m.get("rmse_dense"),
        "MAE": m.get("mae_dense"),
        "Lift vs baseline (%)": m.get("lift_pct"),
        "Fit time (s)": m.get("fit_time_sec"),
    })
s1_df = pd.DataFrame(s1_rows).sort_values("RMSE (dense test)").reset_index(drop=True)

s1_col_left, s1_col_right = st.columns([4, 5])

with s1_col_left:
    st.dataframe(
        _highlight_chosen(s1_df, chosen_s1),
        width="stretch", hide_index=True,
        column_config={
            "RMSE (dense test)": st.column_config.NumberColumn(format="%.3f"),
            "MAE": st.column_config.NumberColumn(format="%.3f"),
            "Lift vs baseline (%)": st.column_config.NumberColumn(format="%+.2f"),
            "Fit time (s)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    if "_baseline_per_pair_mean" in s1:
        b = s1["_baseline_per_pair_mean"]
        st.caption(
            f"Reference baseline (per-pair training mean): RMSE = "
            f"{b['rmse_dense']:.3f}, MAE = {b['mae_dense']:.3f}."
        )

with s1_col_right:
    s1_plot = s1_df.copy()
    s1_plot["color"] = s1_plot["Model"].apply(
        lambda m: "#16a34a" if m == chosen_s1 else "#94a3b8"
    )
    fig_s1 = px.bar(
        s1_plot.iloc[::-1],
        x="Lift vs baseline (%)", y="Model", orientation="h",
        text=s1_plot.iloc[::-1]["Lift vs baseline (%)"].map(lambda v: f"{v:+.2f}%"),
        color="Model",
        color_discrete_map={m: c for m, c in zip(s1_plot["Model"], s1_plot["color"])},
    )
    fig_s1.update_layout(
        showlegend=False, height=320,
        margin=dict(t=20, b=20, l=10, r=10),
        xaxis_title="RMSE lift vs per-pair-mean baseline (%)",
        yaxis_title="",
    )
    fig_s1.update_traces(textposition="outside")
    st.plotly_chart(fig_s1, width="stretch")

st.info(
    f"**Why Ridge?** {rationale.get('stage1', '—')}",
    icon=":material/check_circle:",
)


# ---------------------------------------------------------------------------
# Stage 2 - Store segmentation
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Stage 2 - Store segmentation (clustering)")
st.caption(
    "Five candidates evaluated at fixed k = 3 for an apples-to-apples "
    "comparison. Two metrics: silhouette in the 6-feature space, and "
    "downstream macro-F1 when the resulting cluster one-hots replace the "
    "current ones in the Stage-3 RF. Out-of-course candidates "
    "(Agglomerative, GMM) are flagged but kept for completeness."
)

s2 = ca.get("stage2", {})
chosen_s2 = selected.get("stage2", "KMeans_k3")

s2_rows = []
for name, m in s2.items():
    s2_rows.append({
        "Model": name,
        "In course": "Yes" if m.get("in_course") else "No",
        "Clusters": m.get("n_clusters"),
        "Silhouette": m.get("silhouette"),
        "Downstream macro-F1 (4-class)": m.get("downstream_macro_f1_4class"),
        "Downstream macro-F1 (3-class)": m.get("downstream_macro_f1_3class"),
    })
s2_df = (pd.DataFrame(s2_rows)
         .sort_values("Downstream macro-F1 (4-class)", ascending=False)
         .reset_index(drop=True))

s2_col_left, s2_col_right = st.columns([4, 5])

with s2_col_left:
    st.dataframe(
        _highlight_chosen(s2_df, chosen_s2),
        width="stretch", hide_index=True,
        column_config={
            "Silhouette": st.column_config.NumberColumn(format="%.3f"),
            "Downstream macro-F1 (4-class)": st.column_config.NumberColumn(format="%.3f"),
            "Downstream macro-F1 (3-class)": st.column_config.NumberColumn(format="%.3f"),
        },
    )

with s2_col_right:
    s2_long = s2_df.melt(
        id_vars="Model",
        value_vars=["Silhouette", "Downstream macro-F1 (4-class)"],
        var_name="Metric", value_name="Score",
    )
    fig_s2 = px.bar(
        s2_long, x="Model", y="Score", color="Metric",
        barmode="group",
        color_discrete_map={
            "Silhouette": "#94a3b8",
            "Downstream macro-F1 (4-class)": "#2563eb",
        },
        text="Score",
    )
    fig_s2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig_s2.update_layout(
        height=380, margin=dict(t=20, b=80, l=10, r=10),
        xaxis_title="", yaxis_title="",
        yaxis_range=[0, 1],
        legend=dict(orientation="h", yanchor="bottom", y=-0.45, title=""),
        xaxis_tickangle=-20,
    )
    st.plotly_chart(fig_s2, width="stretch")

st.info(
    f"**Why K-Means (k=3)?** {rationale.get('stage2', '—')}",
    icon=":material/check_circle:",
)


# ---------------------------------------------------------------------------
# Stage 3 - Risk classification
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Stage 3 - Risk classification (4-class)")
st.caption(
    "Six course-catalogue classifiers trained on the same Stage-3 feature "
    "matrix. Each error bar is a 1,000-resample bootstrap 95% CI on "
    "macro-F1. CIs that overlap with Random Forest's are statistically "
    "equivalent. Excluded: kernel SVM (10-iter search at 60K rows is "
    "intractable; LoR stands in as the linear-margin proxy)."
)

s3 = ca.get("stage3", {})
chosen_s3 = selected.get("stage3", "RandomForest")

s3_rows = []
for name, m in s3.items():
    boot4 = m.get("bootstrap_4class", {})
    boot3 = m.get("bootstrap_3class", {})
    s3_rows.append({
        "Model": name,
        "Macro-F1 (4-class)": m.get("f1_macro_4class"),
        "CI low (4)": boot4.get("ci_low"),
        "CI high (4)": boot4.get("ci_high"),
        "Macro-F1 (3-class)": m.get("f1_macro_3class"),
        "CI low (3)": boot3.get("ci_low"),
        "CI high (3)": boot3.get("ci_high"),
        "Fit time (s)": m.get("fit_time_sec"),
    })
s3_df = (pd.DataFrame(s3_rows)
         .sort_values("Macro-F1 (4-class)", ascending=False)
         .reset_index(drop=True))

st.dataframe(
    _highlight_chosen(s3_df, chosen_s3),
    width="stretch", hide_index=True,
    column_config={
        c: st.column_config.NumberColumn(format="%.3f")
        for c in ["Macro-F1 (4-class)", "CI low (4)", "CI high (4)",
                  "Macro-F1 (3-class)", "CI low (3)", "CI high (3)"]
    } | {"Fit time (s)": st.column_config.NumberColumn(format="%.1f")},
)

s3_plot = s3_df.copy().iloc[::-1]
s3_plot["color"] = s3_plot["Model"].apply(
    lambda m: "#16a34a" if m == chosen_s3 else "#94a3b8"
)
fig_s3 = go.Figure()
fig_s3.add_trace(
    go.Bar(
        x=s3_plot["Macro-F1 (4-class)"],
        y=s3_plot["Model"],
        orientation="h",
        marker_color=s3_plot["color"],
        opacity=0.65,
        error_x=dict(
            type="data", symmetric=False,
            array=s3_plot["CI high (4)"] - s3_plot["Macro-F1 (4-class)"],
            arrayminus=s3_plot["Macro-F1 (4-class)"] - s3_plot["CI low (4)"],
            color="#374151", thickness=1.6,
        ),
        text=[f"{v:.3f}  [{lo:.2f}, {hi:.2f}]" for v, lo, hi in zip(
            s3_plot["Macro-F1 (4-class)"], s3_plot["CI low (4)"], s3_plot["CI high (4)"],
        )],
        textposition="outside",
        hovertemplate="%{y}<br>F1 = %{x:.3f}<extra></extra>",
    )
)
fig_s3.update_layout(
    height=420, margin=dict(t=20, b=20, l=10, r=10),
    xaxis_title="Test macro-F1 (4-class)  with bootstrap 95% CI",
    yaxis_title="",
    xaxis_range=[0, 1.0],
    showlegend=False,
)
st.plotly_chart(fig_s3, width="stretch")

st.info(
    f"**Why Random Forest?** {rationale.get('stage3', '—')}",
    icon=":material/check_circle:",
)


# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Selected models")

sel_df = pd.DataFrame(
    [
        {"Stage": "Stage 1 — Demand forecast",
         "Chosen": chosen_s1,
         "Why": rationale.get("stage1", "")},
        {"Stage": "Stage 2 — Store segmentation",
         "Chosen": chosen_s2,
         "Why": rationale.get("stage2", "")},
        {"Stage": "Stage 3 — Risk classifier",
         "Chosen": chosen_s3,
         "Why": rationale.get("stage3", "")},
    ]
)
st.dataframe(sel_df, width="stretch", hide_index=True)
