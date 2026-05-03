"""Page 2 — Store Explorer.

Drill into a single store: 2x2 risk scatter, profile radar vs cluster centroid,
and a sortable SKU table.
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
    APP_TITLE, DEFAULT_AS_OF_DATE, PAGE_ICON,
    QUADRANT_COLOURS, QUADRANT_ORDER, QUADRANT_SYMBOLS,
)
from helpers import (
    available_test_dates, fmt_count, fmt_money,
    load_store_clusters, load_store_features, predictions_at_date,
    recommended_action,
)

st.set_page_config(page_title="Store Explorer · " + APP_TITLE,
                   page_icon=PAGE_ICON, layout="wide")
st.title("Store Explorer")
st.caption("How is each store performing, and what's its inventory posture?")


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
clusters = load_store_clusters()
clusters["Store"] = clusters["Store"].astype(str)
store_options = sorted(clusters["Store"].unique())
dates = available_test_dates()
default_idx = next((i for i, d in enumerate(dates)
                    if d == pd.to_datetime(DEFAULT_AS_OF_DATE)),
                   len(dates) - 1)

f1, f2 = st.columns([2, 3])
with f1:
    store = st.selectbox("Store", store_options, index=0,
                         help=f"{len(store_options)} stores in the cohort.")
with f2:
    as_of = st.select_slider(
        "As-of date",
        options=dates, value=dates[default_idx],
        format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d"),
    )

store_meta = clusters.loc[clusters["Store"] == store].iloc[0]

m1, m2, m3 = st.columns(3)
m1.metric("Cluster", f"{store_meta['cluster_archetype']}",
          help=f"K-Means cluster {int(store_meta['cluster_label'])}")
m2.metric("9-strata cell", f"{store_meta['strata_label']}")
m3.metric("SKU breadth", f"{int(store_meta.get('sku_breadth', 0))}",
          help="Number of distinct SKUs sold by this store in the cohort.")

df = predictions_at_date(as_of)
df = df[df["Store"] == store].copy()

if df.empty:
    st.info(f"No predictions for store **{store}** on {as_of:%Y-%m-%d}.")
    st.stop()

# Compute a markdown-probability proxy = prob_clearance_risk + prob_phase_out
df["markdown_proxy"] = df["prob_clearance_risk"] + df["prob_phase_out"]
df["revenue_contribution"] = (df["qty_on_hand_clean"].fillna(0)
                              * df["unit_price"].fillna(0))
df["DOS_clipped"] = df["DOS"].fillna(np.nan).clip(lower=0.1, upper=365)


# ---------------------------------------------------------------------------
# 2x2 Risk Matrix scatter
# ---------------------------------------------------------------------------
st.subheader(f"2×2 Risk Matrix · Store {store} · {as_of:%Y-%m-%d}")

scatter_df = df.dropna(subset=["DOS_clipped", "markdown_proxy"]).copy()
fig = px.scatter(
    scatter_df,
    x="DOS_clipped", y="markdown_proxy",
    color="predicted_quadrant", color_discrete_map=QUADRANT_COLOURS,
    symbol="predicted_quadrant", symbol_map=QUADRANT_SYMBOLS,
    size=scatter_df["revenue_contribution"].fillna(0).clip(lower=1),
    size_max=22,
    hover_data={
        "Product No": True,
        "Product Category": True if "Product Category" in scatter_df.columns else False,
        "DOS": ":.1f", "trend_ratio": ":.2f",
        "qty_on_hand_clean": True, "DOS_clipped": False,
        "markdown_proxy": ":.2f", "revenue_contribution": ":,.0f",
    },
    category_orders={"predicted_quadrant": QUADRANT_ORDER},
    log_x=True,
    height=480,
)
fig.update_traces(marker=dict(line=dict(width=1, color="white")))
fig.add_vline(x=14, line_dash="dash", line_color="#9ca3af",
              annotation_text="DOS = 14",
              annotation_position="top")
fig.add_hline(y=0.5, line_dash="dash", line_color="#9ca3af",
              annotation_text="Markdown prob = 0.5",
              annotation_position="bottom right")
fig.update_layout(
    xaxis_title="Days of Supply (log scale)",
    yaxis_title="Markdown probability  (Clearance + Phase Out)",
    legend=dict(title="Quadrant", orientation="v"),
    margin=dict(t=30, b=20, l=10, r=10),
)
st.plotly_chart(fig, width='stretch')


# ---------------------------------------------------------------------------
# Quadrant summary + Store profile radar
# ---------------------------------------------------------------------------
left, right = st.columns([3, 4])

with left:
    st.subheader("Quadrant summary")
    summary = (
        df.groupby("predicted_quadrant", observed=True)
        .agg(count=("Product No", "count"),
             dollars=("revenue_contribution", "sum"))
        .reset_index()
    )
    summary["count_pct"] = (summary["count"] / summary["count"].sum() * 100).round(1)
    summary["dollars"] = summary["dollars"].apply(fmt_money)
    summary = summary.set_index("predicted_quadrant").reindex(QUADRANT_ORDER).reset_index()
    summary["count"] = summary["count"].fillna(0).astype(int)
    summary["count_pct"] = summary["count_pct"].fillna(0)
    st.dataframe(
        summary.rename(columns={
            "predicted_quadrant": "Quadrant",
            "count": "Count",
            "count_pct": "%",
            "dollars": "$ Exposure",
        }),
        width='stretch', hide_index=True,
    )

with right:
    st.subheader("Store profile (vs cluster centroid)")
    feats = load_store_features()
    feats["Store"] = feats["Store"].astype(str)
    feat_cols = ["mean_weekly_sales", "velocity_std",
                 "markdown_intensity", "promo_lift_ratio",
                 "return_rate", "sku_breadth"]
    # Z-score each feature across stores (so all axes are comparable)
    z = feats.copy()
    z[feat_cols] = (z[feat_cols] - z[feat_cols].mean()) / z[feat_cols].std().replace(0, 1)

    cluster_id = int(store_meta["cluster_label"])
    centroid_z = (z.merge(clusters[["Store", "cluster_label"]], on="Store")
                  .groupby("cluster_label")[feat_cols].mean())
    this_z = z.loc[z["Store"] == store, feat_cols].iloc[0]
    centroid = centroid_z.loc[cluster_id]

    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(
        r=centroid.values, theta=feat_cols, fill="toself",
        name=f"Cluster {cluster_id} centroid",
        line_color="#94a3b8",
        opacity=0.6,
    ))
    radar.add_trace(go.Scatterpolar(
        r=this_z.values, theta=feat_cols, fill="toself",
        name=f"Store {store}",
        line_color="#2563eb",
        opacity=0.85,
    ))
    radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, gridcolor="#e5e7eb")),
        margin=dict(t=20, b=10, l=20, r=20),
        showlegend=True,
        height=400,
    )
    st.plotly_chart(radar, width='stretch')
    st.caption(f"All values are z-scored across the {len(feats)} stores "
               "(0 = mean, ±1 = one standard deviation).")


# ---------------------------------------------------------------------------
# SKU Table
# ---------------------------------------------------------------------------
st.subheader("SKUs at this store")
quadrant_filter = st.multiselect(
    "Filter quadrants", options=QUADRANT_ORDER, default=QUADRANT_ORDER,
)
sku_table = df[df["predicted_quadrant"].isin(quadrant_filter)].copy()
sku_table = sku_table.assign(
    Action=sku_table.apply(
        lambda r: recommended_action(r["predicted_quadrant"], r.get("DOS")), axis=1),
    confidence=sku_table.apply(
        lambda r: float(r[f"prob_{r['predicted_quadrant'].lower().replace(' ', '_')}"])
        if f"prob_{r['predicted_quadrant'].lower().replace(' ', '_')}" in r else np.nan,
        axis=1),
)

cat_col = "Product Category" if "Product Category" in sku_table.columns else "Product Division"
display_cols = {
    "Product No": "SKU",
    cat_col: "Category",
    "predicted_quadrant": "Quadrant",
    "DOS": "DOS",
    "trend_ratio": "Trend",
    "confidence": "Confidence",
    "qty_on_hand_clean": "Qty",
    "unit_price": "Unit Price",
    "Action": "Recommended Action",
}
sku_table = sku_table[[c for c in display_cols if c in sku_table.columns]].rename(columns=display_cols)

st.dataframe(
    sku_table.sort_values(["Quadrant", "DOS"]),
    width='stretch', hide_index=True, height=420,
    column_config={
        "DOS": st.column_config.NumberColumn(format="%.1f"),
        "Trend": st.column_config.NumberColumn(format="%.2f"),
        "Confidence": st.column_config.ProgressColumn(
            "Confidence", format="%.2f", min_value=0, max_value=1.0),
        "Qty": st.column_config.NumberColumn(format="%.0f"),
        "Unit Price": st.column_config.NumberColumn(format="$%.2f"),
    },
)
st.caption(f"{len(sku_table):,} SKUs match the current filter.")
