"""Page 3 — SKU Deep Dive.

Demand & inventory time series for a single (Store, SKU) pair, plus the
quadrant-probability trajectory and a cross-store comparison.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import (
    APP_TITLE, DEFAULT_AS_OF_DATE, PAGE_ICON,
    QUADRANT_COLOURS, QUADRANT_DESCRIPTIONS, QUADRANT_ORDER,
    TRAIN_END_DATE, TEST_END_DATE,
)
from helpers import (
    available_test_dates, fmt_money,
    load_classification_features, load_daily_grain, load_demand_forecasts,
    load_predictions, recommended_action,
)

st.set_page_config(page_title="SKU Deep Dive · " + APP_TITLE,
                   page_icon=PAGE_ICON, layout="wide")
st.title("SKU Deep Dive")
st.caption("What is the model saying about this specific store-SKU pair, and why?")


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------
preds = load_predictions()
preds["Store"] = preds["Store"].astype(str)
preds["Product No"] = preds["Product No"].astype(str)

stores = sorted(preds["Store"].unique())

# Smart defaults: pick the highest-probability Replenish Now item on the
# default as-of date (most operationally interesting case to demo).
default_date = pd.to_datetime(DEFAULT_AS_OF_DATE)
recent = preds[preds["Transaction Date"] == default_date]
if recent.empty:
    recent = preds[preds["Transaction Date"] == preds["Transaction Date"].max()]
recent_action = recent[recent["predicted_quadrant"] == "Replenish Now"]
if recent_action.empty:
    recent_action = recent.sort_values("prob_clearance_risk", ascending=False)
else:
    recent_action = recent_action.sort_values("prob_replenish_now", ascending=False)
top_pair = recent_action.iloc[0] if not recent_action.empty else recent.iloc[0]
fallback_store, fallback_sku = top_pair["Store"], top_pair["Product No"]
default_store = st.session_state.get("deep_dive_store", fallback_store)
default_sku = st.session_state.get("deep_dive_sku", fallback_sku)

c1, c2, c3 = st.columns([2, 3, 2])
with c1:
    store = st.selectbox("Store", stores,
                         index=stores.index(default_store) if default_store in stores else 0)

skus_at_store = sorted(preds[preds["Store"] == store]["Product No"].unique())
if not skus_at_store:
    st.warning("This store has no test predictions.")
    st.stop()
with c2:
    sku_idx = (skus_at_store.index(default_sku)
               if default_sku in skus_at_store else 0)
    sku = st.selectbox("SKU", skus_at_store, index=sku_idx)

with c3:
    dates = available_test_dates()
    # Prefer a date where the chosen pair actually has a prediction
    pair_dates = sorted(preds[(preds["Store"] == store)
                              & (preds["Product No"] == sku)]["Transaction Date"].unique())
    if pair_dates:
        target = pd.to_datetime(DEFAULT_AS_OF_DATE)
        date_default = max([d for d in pair_dates if d <= target] + [pair_dates[0]])
        default_idx = dates.index(date_default) if date_default in dates else len(dates) - 1
    else:
        default_idx = len(dates) - 1
    as_of = st.select_slider(
        "As-of date",
        options=dates, value=dates[default_idx],
        format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d"),
    )


# ---------------------------------------------------------------------------
# Header pills (predicted quadrant + confidence)
# ---------------------------------------------------------------------------
pair_pred = preds[(preds["Store"] == store) & (preds["Product No"] == sku)]
pair_at_date = pair_pred[pair_pred["Transaction Date"] == pd.to_datetime(as_of)]
if pair_at_date.empty:
    st.warning(
        f"No prediction available for **{store} / {sku}** on "
        f"**{as_of:%Y-%m-%d}**. The model evaluates each pair on a weekly "
        "schedule; pick a different date."
    )
    pair_at_date = pair_pred.tail(1)

predicted_q = pair_at_date.iloc[0]["predicted_quadrant"]
prob_col = f"prob_{predicted_q.lower().replace(' ', '_')}"
confidence = float(pair_at_date.iloc[0].get(prob_col, np.nan))
category = (pair_at_date.iloc[0].get("Product Category")
            or pair_at_date.iloc[0].get("Product Division", "-"))

p1, p2, p3 = st.columns([2, 2, 4])
p1.markdown(
    f"<div style='padding:10px 14px; border-radius:8px; "
    f"background:{QUADRANT_COLOURS.get(predicted_q, '#94a3b8')}; "
    f"color:white; text-align:center; font-weight:700; font-size:18px;'>"
    f"{predicted_q}</div>",
    unsafe_allow_html=True,
)
p2.metric("Confidence", f"{confidence:.2f}" if not np.isnan(confidence) else "—",
          help=f"Probability assigned to the predicted quadrant ({predicted_q}).")
p3.markdown(f"**Category:** {category}  ·  **Recommended action:** "
            f"{recommended_action(predicted_q)}")

st.caption(QUADRANT_DESCRIPTIONS.get(predicted_q, ""))


# ---------------------------------------------------------------------------
# Demand & Inventory time series
# ---------------------------------------------------------------------------
st.subheader("Demand & inventory history")

forecast_cols = ["Store", "Product No", "Transaction Date", "split",
                 "qty_on_hand_clean", "forecast_daily", "forecast_7d",
                 "DOS", "velocity"]
forecast = load_demand_forecasts(columns=forecast_cols, store=store, sku=sku)
daily = load_daily_grain(store, sku)

if daily.empty or forecast.empty:
    st.warning("No daily-grain history for this store-SKU pair.")
    st.stop()

stockout_mask = daily["qty_on_hand_clean"].fillna(1) == 0
markdown_mask = daily["is_clearance"].fillna(0).astype(int) > 0

ts_fig = make_subplots(specs=[[{"secondary_y": True}]])
ts_fig.add_trace(
    go.Scatter(x=daily["Transaction Date"], y=daily["net_qty"],
               mode="lines", name="Actual demand",
               line=dict(color="#2563eb", width=1.4)),
    secondary_y=False,
)
ts_fig.add_trace(
    go.Scatter(x=forecast["Transaction Date"], y=forecast["forecast_daily"],
               mode="lines", name="Forecast",
               line=dict(color="#ea580c", width=1.4, dash="dot")),
    secondary_y=False,
)

# Stockout shading: contiguous date stretches where qty_on_hand_clean == 0
stockout_dates = daily.loc[stockout_mask, "Transaction Date"]
if not stockout_dates.empty:
    ts_fig.add_trace(
        go.Scatter(
            x=stockout_dates,
            y=[0] * len(stockout_dates),
            mode="markers",
            marker=dict(color="#fecaca", size=8, symbol="square"),
            name="Stockout day",
            hovertemplate="Stockout %{x|%Y-%m-%d}<extra></extra>",
        ),
        secondary_y=False,
    )

# Markdown markers
markdown_dates = daily.loc[markdown_mask, "Transaction Date"]
if not markdown_dates.empty:
    ts_fig.add_trace(
        go.Scatter(
            x=markdown_dates,
            y=daily.loc[markdown_mask, "net_qty"].fillna(0),
            mode="markers",
            marker=dict(color="#facc15", size=8, symbol="triangle-up",
                        line=dict(color="#a16207", width=1)),
            name="Markdown / clearance day",
            hovertemplate="Markdown sale %{x|%Y-%m-%d}: %{y} units<extra></extra>",
        ),
        secondary_y=False,
    )

# Inventory line on secondary axis
ts_fig.add_trace(
    go.Scatter(x=forecast["Transaction Date"], y=forecast["qty_on_hand_clean"],
               mode="lines", name="Qty on hand",
               line=dict(color="#16a34a", width=1.0, dash="dash")),
    secondary_y=True,
)

# Train / test boundaries (use add_shape/add_annotation to avoid the Plotly
# bug where add_vline + Timestamp + annotation triggers a sum() of Timestamps,
# which is not supported in modern pandas).
def _vline_with_label(fig, ts: pd.Timestamp, label: str):
    fig.add_shape(
        type="line", xref="x", yref="paper",
        x0=ts, x1=ts, y0=0, y1=1,
        line=dict(color="#9ca3af", dash="dot", width=1),
    )
    fig.add_annotation(
        x=ts, y=1.02, xref="x", yref="paper",
        text=label, showarrow=False,
        font=dict(color="#6b7280", size=11),
        xanchor="left", yanchor="bottom",
    )


train_end = pd.to_datetime(TRAIN_END_DATE)
test_end = pd.to_datetime(TEST_END_DATE)
_vline_with_label(ts_fig, train_end, "Train end")
_vline_with_label(ts_fig, test_end, "Test end")

ts_fig.update_layout(
    height=420, margin=dict(t=30, b=20, l=10, r=10),
    legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    hovermode="x unified",
)
ts_fig.update_yaxes(title_text="Units (sold per day)", secondary_y=False)
ts_fig.update_yaxes(title_text="Qty on hand", secondary_y=True)
st.plotly_chart(ts_fig, width='stretch')


# ---------------------------------------------------------------------------
# Inventory & DOS panel  +  Quadrant probability over time
# ---------------------------------------------------------------------------
panel_left, panel_right = st.columns(2)

with panel_left:
    st.markdown("**Inventory & DOS**")
    inv_fig = make_subplots(specs=[[{"secondary_y": True}]])
    inv_fig.add_trace(
        go.Scatter(x=forecast["Transaction Date"], y=forecast["qty_on_hand_clean"],
                   mode="lines", name="Qty on hand",
                   line=dict(color="#16a34a")),
        secondary_y=False,
    )
    inv_fig.add_trace(
        go.Scatter(x=forecast["Transaction Date"], y=forecast["DOS"].clip(upper=200),
                   mode="lines", name="DOS (capped at 200)",
                   line=dict(color="#7c3aed", dash="dot")),
        secondary_y=True,
    )
    inv_fig.add_hline(y=14, line_dash="dash", line_color="#9ca3af",
                      annotation_text="DOS = 14", annotation_position="bottom right",
                      secondary_y=True)
    inv_fig.update_yaxes(title_text="Qty on hand", secondary_y=False)
    inv_fig.update_yaxes(title_text="Days of supply", secondary_y=True, type="log")
    inv_fig.update_layout(height=320, margin=dict(t=20, b=20, l=10, r=10),
                          legend=dict(orientation="h", yanchor="bottom", y=-0.3),
                          hovermode="x unified")
    st.plotly_chart(inv_fig, width='stretch')

with panel_right:
    st.markdown("**Quadrant probability over the test window**")
    prob_long = pair_pred[[
        "Transaction Date", "prob_healthy", "prob_replenish_now",
        "prob_phase_out", "prob_clearance_risk",
    ]].rename(columns={
        "prob_healthy": "Healthy",
        "prob_replenish_now": "Replenish Now",
        "prob_phase_out": "Phase Out",
        "prob_clearance_risk": "Clearance Risk",
    }).melt(id_vars="Transaction Date", var_name="Quadrant", value_name="prob")

    if prob_long.empty:
        st.info("No test predictions for this pair.")
    else:
        prob_fig = px.area(
            prob_long, x="Transaction Date", y="prob", color="Quadrant",
            color_discrete_map=QUADRANT_COLOURS,
            category_orders={"Quadrant": QUADRANT_ORDER},
        )
        prob_fig.update_layout(
            height=320, margin=dict(t=20, b=20, l=10, r=10),
            yaxis_title="Probability", xaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=-0.3),
            hovermode="x unified",
        )
        prob_fig.update_yaxes(range=[0, 1])
        st.plotly_chart(prob_fig, width='stretch')


# ---------------------------------------------------------------------------
# Feature snapshot table
# ---------------------------------------------------------------------------
st.subheader(f"Feature snapshot at {as_of:%Y-%m-%d}")
feats = load_classification_features()
snap = feats[(feats["Store"].astype(str) == store)
             & (feats["Product No"].astype(str) == sku)
             & (feats["Transaction Date"] == pd.to_datetime(as_of))]
if snap.empty:
    st.info("No feature row for this date — pick a date in the test window.")
else:
    rec = snap.iloc[0]
    cluster_cols = [c for c in snap.columns if c.startswith("cluster_")]
    cluster_id = next((int(c.split("_")[1]) for c in cluster_cols
                       if rec.get(c) == 1), None)
    strata_cols = [c for c in snap.columns if c.startswith("strata_")]
    strata_id = next((c.replace("strata_", "") for c in strata_cols
                      if rec.get(c) == 1), None)

    snap_cols = [
        ("DOS", "Days of supply"),
        ("velocity", "Velocity (units/day)"),
        ("trend_ratio", "Trend ratio"),
        ("variability", "Variability (CV)"),
        ("trail_90d_markdown_share", "Trailing 90d markdown share"),
        ("trail_90d_return_rate", "Trailing 90d return rate"),
        ("trail_90d_anomaly_rate", "Trailing 90d anomaly rate"),
        ("inventory_age_days", "Inventory age (days)"),
        ("days_since_sale_clipped", "Days since last sale"),
        ("DISCOUNT_PCT", "Discount %"),
    ]

    def _fmt(col, val):
        if pd.isna(val):
            return "—"
        if col in {"DOS", "velocity", "trend_ratio", "variability",
                   "trail_90d_markdown_share", "trail_90d_return_rate",
                   "trail_90d_anomaly_rate", "DISCOUNT_PCT"}:
            try:
                return f"{float(val):.3f}"
            except (TypeError, ValueError):
                return str(val)
        if col in {"inventory_age_days", "days_since_sale_clipped"}:
            try:
                return str(int(val))
            except (TypeError, ValueError):
                return str(val)
        return str(val)

    rows = [
        {"Feature": label,
         "Value": _fmt(col, rec[col] if col in snap.columns else np.nan)}
        for col, label in snap_cols
    ]
    rows.append({"Feature": "Cluster",
                 "Value": str(cluster_id) if cluster_id is not None else "—"})
    rows.append({"Feature": "Strata cell",
                 "Value": strata_id if strata_id is not None else "—"})
    snap_df = pd.DataFrame(rows)
    st.dataframe(snap_df, width='stretch', hide_index=True)


# ---------------------------------------------------------------------------
# Cross-store view for this SKU
# ---------------------------------------------------------------------------
st.subheader(f"Cross-store view · SKU {sku} on {as_of:%Y-%m-%d}")
cross = preds[(preds["Product No"] == sku)
              & (preds["Transaction Date"] == pd.to_datetime(as_of))].copy()
if cross.empty:
    st.info("This SKU has no predictions on the chosen date.")
else:
    cross["confidence"] = cross.apply(
        lambda r: float(r[f"prob_{r['predicted_quadrant'].lower().replace(' ', '_')}"]),
        axis=1,
    )
    heatmap_cols = ["Store", "predicted_quadrant",
                    "prob_replenish_now", "prob_clearance_risk",
                    "prob_phase_out", "prob_healthy", "confidence"]
    cross_disp = cross[heatmap_cols].rename(columns={
        "predicted_quadrant": "Quadrant",
        "prob_replenish_now": "P(Replenish)",
        "prob_clearance_risk": "P(Clearance)",
        "prob_phase_out": "P(Phase Out)",
        "prob_healthy": "P(Healthy)",
        "confidence": "Confidence",
    }).sort_values("Confidence", ascending=False)

    st.dataframe(
        cross_disp, width='stretch', hide_index=True, height=300,
        column_config={
            "P(Replenish)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "P(Clearance)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "P(Phase Out)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "P(Healthy)":   st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "Confidence":   st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
        },
    )
