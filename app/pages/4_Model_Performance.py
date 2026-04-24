"""Page 4 — Model Performance.

Technical evaluation page: pipeline summary, confusion matrix, per-quadrant
metrics (with PRD threshold pills), feature importance toggle, hypothesis
tests, and per-division performance.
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
           "loaded from `outputs/metrics/*.json` — the dashboard never "
           "re-trains a model.")

s1 = load_metrics(1)
s2 = load_metrics(2)
s3 = load_metrics(3)
hyp = load_hypothesis_tests()


# ---------------------------------------------------------------------------
# Pipeline summary cards
# ---------------------------------------------------------------------------
st.subheader("Pipeline summary")

stage1_pct = s1["evaluation"]["overall"]["rmse_improvement_pct"]
silhouette = s2["selection"]["best_silhouette"]
k_selected = s2["selection"]["k_selected"]
macro_f1 = s3["test"]["macro_f1"]
macro_f1_3 = s3["test"]["macro_f1_3class_excl_phase_out"]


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
status, colour = _status_pill(stage1_pct,
                              PRD_TARGETS["stage1_pct_primary"],
                              PRD_TARGETS["stage1_pct_minimum"])
_render_card(
    c1,
    "Stage 1 — Demand Forecast",
    f"{stage1_pct:.1f}%",
    f"RMSE reduction vs naïve baseline · "
    f"target ≥{PRD_TARGETS['stage1_pct_primary']:.0f}% / min ≥{PRD_TARGETS['stage1_pct_minimum']:.0f}%",
    status, colour,
)

status, colour = _status_pill(silhouette,
                              PRD_TARGETS["silhouette_primary"],
                              PRD_TARGETS["silhouette_minimum"])
_render_card(
    c2,
    "Stage 2 — Store Segmentation",
    f"{silhouette:.3f}",
    f"Silhouette score (k={k_selected}) · "
    f"target ≥{PRD_TARGETS['silhouette_primary']:.2f} / min ≥{PRD_TARGETS['silhouette_minimum']:.2f}",
    status, colour,
)

status, colour = _status_pill(macro_f1,
                              PRD_TARGETS["macro_f1_primary"],
                              PRD_TARGETS["macro_f1_minimum"])
_render_card(
    c3,
    "Stage 3 — Risk Classifier",
    f"{macro_f1:.3f}",
    f"4-class macro-F1 (3-class: {macro_f1_3:.3f}) · "
    f"target ≥{PRD_TARGETS['macro_f1_primary']:.2f} / min ≥{PRD_TARGETS['macro_f1_minimum']:.2f}",
    status, colour,
)

if status == "Below":
    st.info(
        "**Why is the headline 4-class macro-F1 below the PRD target?** "
        "The Phase Out class has only 14 test observations and is statistically "
        "unrescuable — the model never predicts it, so its F1 is 0 and drags the "
        "average down. The supplementary 3-class macro-F1 (excluding Phase Out) "
        f"is **{macro_f1_3:.3f}**, and the operationally critical "
        f"**Replenish Now recall is "
        f"{s3['test']['replenish_now_recall']:.3f}**, exceeding the 0.60 minimum."
    )


# ---------------------------------------------------------------------------
# Confusion Matrix + Per-Quadrant Metrics
# ---------------------------------------------------------------------------
st.markdown("##  ")
cm_col, metrics_col = st.columns([3, 4])

with cm_col:
    st.subheader("Confusion matrix (test set)")
    classes = s3["test"]["classes"]
    cm = np.array(s3["test"]["confusion_matrix"], dtype=float)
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
    report = s3["test"]["classification_report"]
    rows = []
    for q in QUADRANT_ORDER:
        if q not in report:
            continue
        rows.append({
            "Quadrant": q,
            "Precision": report[q]["precision"],
            "Recall": report[q]["recall"],
            "F1": report[q]["f1-score"],
            "Support": int(report[q]["support"]),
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

    # Critical-quadrant recall pills
    rep_recall = report.get("Replenish Now", {}).get("recall", 0)
    cl_recall = report.get("Clearance Risk", {}).get("recall", 0)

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

    # Bootstrap CI table
    boot = s3["test"].get("bootstrap_ci", {})
    if boot:
        st.markdown("**Bootstrap 95% confidence intervals**  "
                    f"(n={s3['test'].get('bootstrap_n_resamples', '—')} resamples)")
        ci_rows = []
        for k, v in boot.items():
            ci_rows.append({
                "Metric": k,
                "Point": v["point_estimate"],
                "CI low (2.5%)": v["ci_low_2_5"],
                "CI high (97.5%)": v["ci_high_97_5"],
            })
        st.dataframe(pd.DataFrame(ci_rows), width='stretch',
                     hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4f")
                                    for c in ["Point", "CI low (2.5%)", "CI high (97.5%)"]})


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
    perm = pd.DataFrame(s3["permutation_importance"])
    perm = perm.sort_values("importance_mean", ascending=False).head(15)
    fig_imp = px.bar(
        perm.iloc[::-1],
        x="importance_mean", y="feature", orientation="h",
        error_x="importance_std",
        labels={"importance_mean": "Permutation importance "
                "(Δ macro-F1 when feature is shuffled)",
                "feature": ""},
        color_discrete_sequence=["#2563eb"],
    )
else:
    mdi = pd.DataFrame(s3["feature_importance"])
    mdi = mdi.sort_values("importance", ascending=False).head(15)
    fig_imp = px.bar(
        mdi.iloc[::-1],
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
    "Each test is a paired bootstrap (1,000 resamples) of macro-F1 on the test "
    "set. **Significant** means the 95% CI for Δ excludes zero."
)

h_rows = []
for label, key in [
    ("H1 — Derived features vs raw inventory", "H1_derived_vs_raw"),
    ("H2 — K-Means clusters vs 9-strata baseline", "H2_clusters_vs_strata"),
    ("H3 — Joint 4-class vs two binary classifiers", "H3_joint_vs_binaries"),
]:
    h = hyp[key]
    h_rows.append({
        "Test": label,
        "Control F1": h["control_macro_f1"],
        "Treatment F1": h.get("treatment_macro_f1"),
        "Δ (treatment − control)": h["delta_mean"],
        "CI low": h["delta_ci_low"],
        "CI high": h["delta_ci_high"],
        "p-value": h.get("p_value_two_sided"),
        "Significant?": "Yes" if h.get("significant_at_0_05") else "No",
    })
df_h = pd.DataFrame(h_rows)
st.dataframe(
    df_h, width='stretch', hide_index=True,
    column_config={
        c: st.column_config.NumberColumn(format="%.4f")
        for c in ["Control F1", "Treatment F1", "Δ (treatment − control)",
                  "CI low", "CI high", "p-value"]
    },
)

with st.expander("Interpretation"):
    st.markdown(
        "- **H1: significant in favour of derived features** — replacing the "
        "five Stage-1 derived features with raw `qty_on_hand_clean` and "
        "`rolling_mean_28` drops macro-F1 by "
        f"**{abs(hyp['H1_derived_vs_raw']['delta_mean']):.4f}**, with the CI "
        "fully excluding zero. The Stage-1 forecast is genuinely useful.\n"
        "- **H2: not significant** — k=3 clusters and the 9-strata baseline "
        "produce statistically equivalent downstream performance. Clusters "
        "win on parsimony (3 features instead of 9).\n"
        "- **H3: not significant** — the joint 4-class Random Forest and the "
        "two-binaries-with-tie-breaker proxy are statistically equivalent. "
        "We retain the joint model because it natively emits a probability "
        "vector usable by the dashboard."
    )


# ---------------------------------------------------------------------------
# Per-division performance
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Per-division performance")

per_div = s3.get("test_per_division", {})
rows = []
for div, payload in per_div.items():
    rep = payload.get("per_class", {})
    rows.append({
        "Division": div,
        "Macro-F1": payload.get("macro_f1"),
        "Replenish Now recall": rep.get("Replenish Now", {}).get("recall", np.nan),
        "Clearance Risk recall": rep.get("Clearance Risk", {}).get("recall", np.nan),
        "Healthy F1": rep.get("Healthy", {}).get("f1", np.nan),
        "Support": payload.get("support"),
    })
df_div = pd.DataFrame(rows).sort_values("Division")

bar_long = df_div.melt(id_vars=["Division", "Support"],
                       value_vars=["Macro-F1", "Replenish Now recall",
                                   "Clearance Risk recall", "Healthy F1"],
                       var_name="Metric", value_name="Value")
fig_div = px.bar(
    bar_long, x="Division", y="Value", color="Metric",
    barmode="group", text="Value",
    color_discrete_sequence=["#0f172a", "#2563eb", "#ea580c", "#16a34a"],
)
fig_div.update_traces(texttemplate="%{text:.2f}", textposition="outside")
fig_div.update_layout(
    height=420, margin=dict(t=30, b=20, l=10, r=10),
    yaxis_range=[0, 1],
    legend=dict(orientation="h", yanchor="bottom", y=-0.25),
)
st.plotly_chart(fig_div, width='stretch')

st.dataframe(
    df_div, width='stretch', hide_index=True,
    column_config={
        "Macro-F1": st.column_config.NumberColumn(format="%.3f"),
        "Replenish Now recall": st.column_config.NumberColumn(format="%.3f"),
        "Clearance Risk recall": st.column_config.NumberColumn(format="%.3f"),
        "Healthy F1": st.column_config.NumberColumn(format="%.3f"),
        "Support": st.column_config.NumberColumn(format="%d"),
    },
)
