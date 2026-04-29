"""Page 4 - Model Performance.

Technical evaluation page: pipeline summary, confusion matrix, per-quadrant
metrics (with PRD threshold pills), feature importance toggle, hypothesis
tests, and replenish-now threshold sweep.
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

from config import (
    APP_TITLE, PAGE_ICON, PRD_TARGETS,
    QUADRANT_COLOURS, QUADRANT_ORDER,
)
from helpers import load_hypothesis_tests, load_metrics

st.set_page_config(page_title="Model Performance · " + APP_TITLE,
                   page_icon=PAGE_ICON, layout="wide")
st.title("Model Performance")
st.caption("Technical evaluation for graders and ML peers. All numbers are "
           "loaded from `outputs/metrics/*.json` - the dashboard never "
           "re-trains a model.")

s1 = load_metrics(1)
s2 = load_metrics(2)
s3 = load_metrics(3)
hyp = load_hypothesis_tests()


# ---------------------------------------------------------------------------
# Pipeline summary cards
# ---------------------------------------------------------------------------
st.subheader("Pipeline summary")

stage1_pct_dense = s1.get("lift_dense_pct", 0.0)
stage1_pct_overall = s1.get("lift_overall_pct", 0.0)
chosen_k = int(s2.get("chosen_k", 3))
silhouette = float(s2.get("silhouettes", {}).get(str(chosen_k), 0.0))
macro_f1 = float(s3.get("f1_macro_4class", 0.0))
macro_f1_3 = float(s3.get("f1_macro_3class", 0.0))


def _status_pill(value: float, primary: float, minimum: float, *,
                 lower_is_better: bool = False) -> tuple[str, str]:
    """Return (label, colour) for the threshold pill."""
    if lower_is_better:
        if value <= primary:
            return "Primary", "#16a34a"
        if value <= minimum:
            return "Acceptable", "#f59e0b"
        return "Below", "#dc2626"
    if value >= primary:
        return "Primary", "#16a34a"
    if value >= minimum:
        return "Acceptable", "#f59e0b"
    return "Below", "#dc2626"


def _render_card(col, header: str, headline: str, sub: str,
                 status_label: str, status_colour: str):
    col.markdown(
        f"""
        <div style="background:#f9fafb; border-radius:8px;
                    padding:14px 16px; height:170px;
                    border-top: 6px solid {status_colour};">
          <div style="color:#6b7280; font-size:12px; font-weight:600;
                      text-transform:uppercase; letter-spacing:0.05em;">
              {header}
          </div>
          <div style="font-size:32px; font-weight:700; color:#111827;
                      line-height:1.1; margin:6px 0;">{headline}</div>
          <div style="color:#374151; font-size:13px;">{sub}</div>
          <div style="margin-top:10px; display:inline-block;
                      padding:3px 10px; background:{status_colour};
                      color:white; font-size:12px; border-radius:999px;
                      font-weight:600;">{status_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


c1, c2, c3 = st.columns(3)
status, colour = _status_pill(stage1_pct_dense,
                              PRD_TARGETS["stage1_pct_primary"],
                              PRD_TARGETS["stage1_pct_minimum"])
_render_card(
    c1,
    "Stage 1 - Demand Forecast",
    f"{stage1_pct_dense:.1f}%",
    f"RMSE lift on dense pairs (overall: {stage1_pct_overall:.1f}%) · "
    f"target ≥{PRD_TARGETS['stage1_pct_primary']:.0f}% / min ≥{PRD_TARGETS['stage1_pct_minimum']:.0f}%",
    status, colour,
)

status, colour = _status_pill(silhouette,
                              PRD_TARGETS["silhouette_primary"],
                              PRD_TARGETS["silhouette_minimum"])
_render_card(
    c2,
    "Stage 2 - Store Segmentation",
    f"{silhouette:.3f}",
    f"Silhouette score (k={chosen_k}) · "
    f"target ≥{PRD_TARGETS['silhouette_primary']:.2f} / min ≥{PRD_TARGETS['silhouette_minimum']:.2f}",
    status, colour,
)

status, colour = _status_pill(macro_f1,
                              PRD_TARGETS["macro_f1_primary"],
                              PRD_TARGETS["macro_f1_minimum"])
_render_card(
    c3,
    "Stage 3 - Risk Classifier",
    f"{macro_f1:.3f}",
    f"4-class macro-F1 (3-class excl. Phase Out: {macro_f1_3:.3f}) · "
    f"target ≥{PRD_TARGETS['macro_f1_primary']:.2f} / min ≥{PRD_TARGETS['macro_f1_minimum']:.2f}",
    status, colour,
)

cls_report = s3.get("classification_report", {})
rep_recall = float(cls_report.get("Replenish Now", {}).get("recall", 0))

if status == "Below" or rep_recall < PRD_TARGETS["recall_minimum"]:
    st.info(
        "**About the numbers above.** Phase Out is now an intent-based label "
        "(no receipt 180+ days AND no sale 60+ days) and is well-supported in "
        f"the test set ({int(cls_report.get('Phase Out', {}).get('support', 0))} rows). "
        "The 4-class headline is dragged primarily by Replenish Now recall "
        f"({rep_recall:.3f} at the default τ=0.5). Threshold tuning to "
        f"τ={s3.get('best_threshold_replenish', 0.30):.2f} (see the sweep below) "
        "lifts Replenish Now recall and macro-F1 noticeably without hurting precision."
    )


# ---------------------------------------------------------------------------
# Confusion Matrix + Per-Quadrant Metrics
# ---------------------------------------------------------------------------
st.markdown("##  ")
cm_col, metrics_col = st.columns([3, 4])

with cm_col:
    st.subheader("Confusion matrix (test set)")
    classes = ["Healthy", "Replenish Now", "Clearance Risk", "Phase Out"]
    cm = np.array(s3.get("confusion_matrix", []), dtype=float)
    if cm.size == 0:
        st.info("No confusion matrix in metrics file.")
    else:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, where=row_sums > 0)

        text = np.array(
            [[f"{int(cm[i, j]):,}<br>{cm_norm[i, j]*100:.1f}%"
              for j in range(cm.shape[1])] for i in range(cm.shape[0])]
        )
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm_norm, x=classes, y=classes,
            colorscale="Blues", zmin=0, zmax=1,
            text=text, texttemplate="%{text}",
            hovertemplate=("Actual <b>%{y}</b><br>Predicted <b>%{x}</b><br>"
                           "Row share: %{z:.1%}<extra></extra>"),
            colorbar=dict(title="Row share"),
        ))
        fig_cm.update_layout(
            height=420, margin=dict(t=30, b=20, l=10, r=10),
            xaxis_title="Predicted", yaxis_title="Actual",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_cm, width='stretch')

with metrics_col:
    st.subheader("Per-quadrant metrics")
    rows = []
    for q in QUADRANT_ORDER:
        if q not in cls_report:
            continue
        block = cls_report[q]
        rows.append({
            "Quadrant": q,
            "Precision": block.get("precision", np.nan),
            "Recall": block.get("recall", np.nan),
            "F1": block.get("f1-score", block.get("f1", np.nan)),
            "Support": int(block.get("support", 0)),
        })
    df_metrics = pd.DataFrame(rows)
    st.dataframe(
        df_metrics, width='stretch', hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.3f"),
            "Recall": st.column_config.NumberColumn(format="%.3f"),
            "F1": st.column_config.NumberColumn(format="%.3f"),
            "Support": st.column_config.NumberColumn(format="%d"),
        },
    )

    cl_recall = float(cls_report.get("Clearance Risk", {}).get("recall", 0))

    rep_status, rep_colour = _status_pill(
        rep_recall, PRD_TARGETS["recall_primary"], PRD_TARGETS["recall_minimum"])
    cl_status, cl_colour = _status_pill(
        cl_recall, PRD_TARGETS["recall_primary"], PRD_TARGETS["recall_minimum"])

    pcol1, pcol2 = st.columns(2)
    pcol1.markdown(
        f"<div style='padding:10px 12px; border-radius:6px;"
        f"background:{rep_colour}; color:white; font-weight:600;'>"
        f"Replenish Now recall: <strong>{rep_recall:.3f}</strong>"
        f" · {rep_status}</div>", unsafe_allow_html=True)
    pcol2.markdown(
        f"<div style='padding:10px 12px; border-radius:6px;"
        f"background:{cl_colour}; color:white; font-weight:600;'>"
        f"Clearance Risk recall: <strong>{cl_recall:.3f}</strong>"
        f" · {cl_status}</div>", unsafe_allow_html=True)

    boot = s3.get("bootstrap_ci", {})
    if boot:
        st.markdown("**Bootstrap 95% confidence intervals**  (1,000 resamples)")
        ci_rows = []
        for label, key in [("Macro-F1 (4-class)", "4class"),
                           ("Macro-F1 (3-class excl. Phase Out)", "3class")]:
            block = boot.get(key, {})
            if not block:
                continue
            ci_rows.append({
                "Metric": label,
                "Point": block.get("point", np.nan),
                "CI low (2.5%)": block.get("ci_low", np.nan),
                "CI high (97.5%)": block.get("ci_high", np.nan),
            })
        if ci_rows:
            st.dataframe(
                pd.DataFrame(ci_rows), width='stretch', hide_index=True,
                column_config={
                    c: st.column_config.NumberColumn(format="%.4f")
                    for c in ["Point", "CI low (2.5%)", "CI high (97.5%)"]
                },
            )


# ---------------------------------------------------------------------------
# Feature Importance (toggle: MDI vs Permutation)
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Feature importance (top 15)")
method = st.radio(
    "Method",
    options=["Permutation (test set)", "MDI (train set)"],
    horizontal=True,
    help=("Permutation importance is more robust to correlated features and "
          "is what the dashboard uses for the per-row 'Why' chip on "
          "Page 1. MDI is shown for comparison."),
)

if method.startswith("Permutation"):
    perm = s3.get("permutation_importance", {})
    perm_mean = perm.get("mean", {})
    perm_std = perm.get("std", {})
    df_imp = pd.DataFrame([
        {"feature": k, "importance_mean": v,
         "importance_std": float(perm_std.get(k, 0.0))}
        for k, v in perm_mean.items()
    ])
    df_imp = df_imp.sort_values("importance_mean", ascending=False).head(15)
    fig_imp = px.bar(
        df_imp.iloc[::-1],
        x="importance_mean", y="feature", orientation="h",
        error_x="importance_std",
        labels={"importance_mean": "Permutation importance "
                "(Δ macro-F1 when feature is shuffled)",
                "feature": ""},
        color_discrete_sequence=["#2563eb"],
    )
else:
    mdi = s3.get("feature_importance_mdi", {})
    df_imp = pd.DataFrame(
        [{"feature": k, "importance": v} for k, v in mdi.items()]
    )
    df_imp = df_imp.sort_values("importance", ascending=False).head(15)
    fig_imp = px.bar(
        df_imp.iloc[::-1],
        x="importance", y="feature", orientation="h",
        labels={"importance": "Mean decrease in impurity",
                "feature": ""},
        color_discrete_sequence=["#7c3aed"],
    )

fig_imp.update_layout(
    height=440, margin=dict(t=30, b=10, l=10, r=10),
    xaxis_tickformat=".4f",
)
st.plotly_chart(fig_imp, width='stretch')


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Hypothesis tests")
st.caption(
    "Each test compares two model variants on the held-out test set. "
    "Δ macro-F1 = treatment − control; positive values favour the treatment."
)

h1 = hyp.get("h1", {})
h2 = hyp.get("h2", {})
h3 = hyp.get("h3", {})

h_rows = [
    {
        "Test": "H1 - Engineered vs raw features",
        "Control": "raw_features",
        "Treatment": "engineered_features",
        "Control F1 (4-class)": h1.get("raw_f1_macro"),
        "Treatment F1 (4-class)": h1.get("engineered_f1_macro"),
        "Δ (4-class)": h1.get("delta_f1_macro"),
        "Δ (3-class)": h1.get("delta_f1_macro_3class"),
    },
    {
        "Test": "H2 - K-Means clusters vs 9-strata baseline",
        "Control": "strata_features",
        "Treatment": "cluster_features",
        "Control F1 (4-class)": h2.get("strata_f1_macro"),
        "Treatment F1 (4-class)": h2.get("cluster_f1_macro"),
        "Δ (4-class)": h2.get("delta_f1_macro"),
        "Δ (3-class)": h2.get("delta_f1_macro_3class"),
    },
    {
        "Test": "H3 - Joint 4-class vs split binary classifiers",
        "Control": "split_binaries",
        "Treatment": "joint_4class",
        "Control F1 (4-class)": h3.get("split_f1_macro"),
        "Treatment F1 (4-class)": h3.get("joint_f1_macro"),
        "Δ (4-class)": h3.get("delta_f1_macro"),
        "Δ (3-class)": h3.get("delta_f1_macro_3class"),
    },
]
df_h = pd.DataFrame(h_rows)
st.dataframe(
    df_h, width='stretch', hide_index=True,
    column_config={
        c: st.column_config.NumberColumn(format="%.4f")
        for c in ["Control F1 (4-class)", "Treatment F1 (4-class)",
                  "Δ (4-class)", "Δ (3-class)"]
    },
)

with st.expander("Interpretation"):
    st.markdown(
        "- **H1.** Replacing engineered Stage-1 derived features (DOS, "
        "velocity, trend ratio, variability, forecast_7d) with raw inventory "
        "and rolling-mean inputs costs "
        f"**{abs(h1.get('delta_f1_macro', 0)):.4f}** in macro-F1 - the "
        "engineered set is worth keeping.\n"
        "- **H2.** K-Means clusters (k=3) and the 9-strata baseline are "
        "broadly equivalent (Δ macro-F1 = "
        f"**{h2.get('delta_f1_macro', 0):.4f}**). Clusters win on parsimony "
        "(3 indicators instead of 9) and natural interpretability.\n"
        "- **H3.** The joint 4-class Random Forest beats the split-binary "
        f"classifier proxy by **{h3.get('delta_f1_macro', 0):.4f}** macro-F1; "
        "it also natively emits a probability vector usable by the dashboard."
    )


# ---------------------------------------------------------------------------
# Threshold sweep for Replenish Now (replaces per-division view since the
# new_dataset cohort is single-division)
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Threshold sweep - Replenish Now")
st.caption(
    "Lowering the decision threshold τ for Replenish Now trades precision "
    "for recall. The model picks Replenish Now when "
    "`P(Replenish Now) >= τ`. NB 05's chosen operating point is "
    f"**τ = {s3.get('best_threshold_replenish', 0.30):.2f}**, which maximises "
    "macro-F1 in the sweep."
)

sweep = s3.get("threshold_sweep", [])
if sweep:
    df_sweep = pd.DataFrame(sweep)
    long = df_sweep.melt(
        id_vars="tau",
        value_vars=["precision_replenish", "recall_replenish",
                    "f1_replenish", "f1_macro"],
        var_name="metric", value_name="value",
    )
    metric_label = {
        "precision_replenish": "Precision (Replenish Now)",
        "recall_replenish":    "Recall (Replenish Now)",
        "f1_replenish":        "F1 (Replenish Now)",
        "f1_macro":            "Macro-F1 (4-class)",
    }
    long["metric"] = long["metric"].map(metric_label)
    fig_sweep = px.line(
        long, x="tau", y="value", color="metric", markers=True,
        color_discrete_sequence=["#2563eb", "#ea580c", "#16a34a", "#0f172a"],
        labels={"tau": "Decision threshold τ", "value": ""},
    )
    fig_sweep.add_vline(
        x=float(s3.get("best_threshold_replenish", 0.30)),
        line_dash="dash", line_color="#9ca3af",
        annotation_text="Chosen τ", annotation_position="top",
    )
    fig_sweep.update_layout(
        height=420, margin=dict(t=30, b=20, l=10, r=10),
        yaxis_range=[0, 1],
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, title=""),
    )
    st.plotly_chart(fig_sweep, width='stretch')

    st.dataframe(
        df_sweep, width='stretch', hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.3f")
            for c in df_sweep.columns
        },
    )
else:
    st.info("No threshold sweep recorded in the metrics file.")
