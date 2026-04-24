"""Cached data loaders and utility functions for the dashboard.

Single source-of-truth for I/O. Pages import from here; they never load
artefacts directly. All loaders use `@st.cache_data` (data) or
`@st.cache_resource` (mutable objects like fitted models).
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from config import (
    FEATURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    QUADRANT_COLOURS,
    QUADRANT_ORDER,
)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    """Risk predictions for the test window (~80 K rows, 17 cols)."""
    path = PREDICTIONS_DIR / "risk_predictions.parquet"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB 04 first.")
        st.stop()
    df = pd.read_parquet(path)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    return df


@st.cache_data(show_spinner=False)
def load_demand_forecasts(
    columns: Optional[list[str]] = None,
    store: Optional[str] = None,
    sku: Optional[str] = None,
) -> pd.DataFrame:
    """Daily forecasts (large: 2.6 M rows). Always pass either a `store` or
    `sku` filter when calling per-page; only Page 1's KPI logic loads the full
    file."""
    path = PREDICTIONS_DIR / "demand_forecasts.parquet"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB 02 first.")
        st.stop()
    df = pd.read_parquet(path, columns=columns)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    if store is not None:
        df = df[df["Store"].astype(str) == str(store)]
    if sku is not None:
        df = df[df["Product No"].astype(str) == str(sku)]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_store_clusters() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_DIR / "store_clusters.csv")


@st.cache_data(show_spinner=False)
def load_store_features() -> pd.DataFrame:
    return pd.read_csv(FEATURES_DIR / "store_features.csv")


@st.cache_data(show_spinner=False)
def load_classification_features() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_DIR / "classification_features.parquet")


@st.cache_data(show_spinner=False)
def load_metrics(stage: int) -> dict:
    path = METRICS_DIR / f"stage{stage}_metrics.json"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB {1 + stage} first.")
        st.stop()
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_hypothesis_tests() -> dict:
    path = METRICS_DIR / "hypothesis_tests.json"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB 05 first.")
        st.stop()
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_label_distribution() -> dict:
    with open(PREDICTIONS_DIR / "label_distribution.json") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_rf_classifier():
    import joblib
    return joblib.load(MODELS_DIR / "rf_classifier.joblib")


@st.cache_data(show_spinner=False)
def load_daily_grain(store: str, sku: str) -> pd.DataFrame:
    """Filtered daily store-SKU rows (used by SKU Deep Dive)."""
    path = FEATURES_DIR / "daily_store_sku.parquet"
    df = pd.read_parquet(path)
    df = df[(df["Store"].astype(str) == str(store)) & (df["Product No"].astype(str) == str(sku))].copy()
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    return df.sort_values("Transaction Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pre-aggregated helpers (cached separately for speed)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def latest_prices_by_pair() -> pd.DataFrame:
    """For each (Store, Product No), the most recent **non-zero** unit selling
    and cost prices.

    Three-tier resolution per pair:
      1. Most recent inventory snapshot row with `Stock Unit Selling Price > 0`
      2. Most recent realised sale price (= `net_revenue / net_qty` on days
         with `net_qty > 0`)
      3. Falls back to 0 only when neither signal exists for the pair.

    Stockout snapshots can record price = 0 even when the SKU itself is
    priced > $0; the realised-sale fallback recovers prices for items that
    have never had a positive inventory snapshot. Without it, every
    Replenish-Now KPI would zero out (Replenish-Now items are almost by
    definition out of stock).
    """
    cols = ["Store", "Product No", "Transaction Date",
            "Stock Unit Selling Price", "Stock Unit Cost Price",
            "net_qty", "net_revenue"]
    df = pd.read_parquet(FEATURES_DIR / "daily_store_sku.parquet", columns=cols)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    df = df.rename(columns={
        "Stock Unit Selling Price": "inv_price",
        "Stock Unit Cost Price": "unit_cost",
    })
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)

    # Tier 1: latest inventory price > 0
    inv_nonzero = df[df["inv_price"] > 0].sort_values("Transaction Date")
    inv_price = (inv_nonzero.groupby(["Store", "Product No"], observed=True)
                 .tail(1)[["Store", "Product No", "inv_price"]])

    # Tier 2: latest realised sale price (revenue / qty)
    sales = df[(df["net_qty"] > 0) & (df["net_revenue"] > 0)].copy()
    sales["sale_price"] = sales["net_revenue"] / sales["net_qty"]
    sales = sales.sort_values("Transaction Date")
    sale_price = (sales.groupby(["Store", "Product No"], observed=True)
                  .tail(1)[["Store", "Product No", "sale_price"]])

    # Cost fallback (inventory only)
    nonzero_cost = df[df["unit_cost"] > 0].sort_values("Transaction Date")
    last_cost = (nonzero_cost.groupby(["Store", "Product No"], observed=True)
                 .tail(1)[["Store", "Product No", "unit_cost"]])

    out = (df[["Store", "Product No"]].drop_duplicates()
           .merge(inv_price, on=["Store", "Product No"], how="left")
           .merge(sale_price, on=["Store", "Product No"], how="left")
           .merge(last_cost, on=["Store", "Product No"], how="left"))
    out["unit_price"] = out["inv_price"].fillna(out["sale_price"]).fillna(0.0)
    out["unit_cost"] = out["unit_cost"].fillna(0.0)
    return out[["Store", "Product No", "unit_price", "unit_cost"]].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def historical_velocity_by_pair() -> pd.DataFrame:
    """Per-pair mean daily net_qty over days when stock was available
    (`qty_on_hand_clean > 0`). Captures pre-stockout demand baseline so that
    Replenish-Now items with zero recent observed demand still get a non-zero
    "Lost-sales risk" KPI.
    """
    cols = ["Store", "Product No", "qty_on_hand_clean", "net_qty"]
    df = pd.read_parquet(FEATURES_DIR / "daily_store_sku.parquet", columns=cols)
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)
    df = df[df["qty_on_hand_clean"] > 0]
    out = (df.groupby(["Store", "Product No"], observed=True)["net_qty"]
           .mean().reset_index().rename(columns={"net_qty": "hist_velocity"}))
    return out


@st.cache_data(show_spinner=False)
def predictions_at_date(as_of_date: pd.Timestamp,
                        divisions: Optional[list[str]] = None) -> pd.DataFrame:
    """Predictions filtered to one as-of date and (optionally) divisions, joined
    with Stage-1 features (DOS, velocity, etc.), unit price, and a historical
    velocity baseline."""
    preds = load_predictions()
    preds = preds[preds["Transaction Date"] == pd.to_datetime(as_of_date)].copy()
    if divisions:
        preds = preds[preds["Product Division"].isin(divisions)]

    # Join Stage-1 features for the same (Store, SKU, Date)
    stage1_cols = ["Store", "Product No", "Transaction Date",
                   "qty_on_hand_clean", "forecast_7d", "DOS", "velocity",
                   "trend_ratio", "variability"]
    feats = pd.read_parquet(PREDICTIONS_DIR / "demand_forecasts.parquet", columns=stage1_cols)
    feats["Transaction Date"] = pd.to_datetime(feats["Transaction Date"])
    feats = feats[feats["Transaction Date"] == pd.to_datetime(as_of_date)]
    feats["Store"] = feats["Store"].astype(str)
    feats["Product No"] = feats["Product No"].astype(str)

    merged = preds.merge(feats, on=["Store", "Product No", "Transaction Date"], how="left")
    merged = merged.merge(latest_prices_by_pair(), on=["Store", "Product No"], how="left")
    merged = merged.merge(historical_velocity_by_pair(), on=["Store", "Product No"], how="left")
    return merged.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def available_test_dates() -> list[pd.Timestamp]:
    return sorted(load_predictions()["Transaction Date"].unique())


@st.cache_data(show_spinner=False)
def available_divisions() -> list[str]:
    return sorted(load_predictions()["Product Division"].unique())


@st.cache_data(show_spinner=False)
def available_stores() -> list[str]:
    return sorted(load_predictions()["Store"].astype(str).unique())


# ---------------------------------------------------------------------------
# Per-instance feature contribution ("Why" chip)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def feature_importance_lookup() -> pd.DataFrame:
    """Two columns: feature, importance_mean. Permutation importance (test set,
    n_repeats=5, scoring=macro-F1). Falls back to MDI if permutation absent."""
    s3 = load_metrics(3)
    perm = s3.get("permutation_importance", []) or s3.get("feature_importance", [])
    df = pd.DataFrame(perm)
    if "importance_mean" in df.columns:
        df = df.rename(columns={"importance_mean": "importance"})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def explain_prediction(store: str, sku: str, as_of_date: pd.Timestamp,
                       top_n: int = 2) -> list[dict]:
    """Return the top-N contributing features for a single (Store, SKU, Date)
    prediction.

    Contribution = z-scored |feature_value| × global_importance, normalised.
    Z-scoring is across the test set so each feature speaks in the same units.
    """
    feats = load_classification_features()
    row = feats[(feats["Store"].astype(str) == str(store)) &
                (feats["Product No"].astype(str) == str(sku)) &
                (feats["Transaction Date"] == pd.to_datetime(as_of_date))]
    if row.empty:
        return []

    importance = feature_importance_lookup()
    importance = importance.set_index("feature")["importance"].to_dict()

    feature_lists = load_metrics(3)["feature_lists"]
    feat_cols = feature_lists["features_cluster_arm"]
    test_pop = feats[feats["split"] == "test"][feat_cols]
    means = test_pop.mean()
    stds = test_pop.std().replace(0, 1)

    contribs = []
    for col in feat_cols:
        if col not in row.columns or col not in importance:
            continue
        val = float(row.iloc[0][col])
        z = abs((val - means[col]) / stds[col])
        contribs.append({
            "feature": col,
            "value": val,
            "z_abs": float(z),
            "importance": float(importance[col]),
            "contribution": float(z * importance[col]),
        })

    contribs.sort(key=lambda r: r["contribution"], reverse=True)
    total = sum(c["contribution"] for c in contribs) or 1.0
    for c in contribs:
        c["contribution_pct"] = round(100 * c["contribution"] / total, 1)
    return contribs[:top_n]


# ---------------------------------------------------------------------------
# Quadrant utilities
# ---------------------------------------------------------------------------

def quadrant_colour(q: str) -> str:
    return QUADRANT_COLOURS.get(q, "#94a3b8")


def quadrant_kpi_dollars(df_at_date: pd.DataFrame) -> dict[str, float]:
    """Compute one $ figure per quadrant from a date-filtered prediction
    dataframe (already joined with `unit_price` and `qty_on_hand_clean`)."""
    out: dict[str, float] = {q: 0.0 for q in QUADRANT_ORDER}
    if df_at_date.empty or "unit_price" not in df_at_date.columns:
        return out

    df = df_at_date.fillna({"unit_price": 0.0, "qty_on_hand_clean": 0.0,
                            "velocity": 0.0, "forecast_7d": 0.0})
    grouped = df.groupby("predicted_quadrant", observed=True)

    # Lost-sales risk for Replenish Now: 14-day projected revenue at the
    # historical-baseline velocity (mean daily net_qty when stock was
    # available). Falls back to forecast_7d × 2 if no history exists.
    # The historical baseline matters because most Replenish-Now items are
    # currently stocked-out (qty_on_hand=0), which collapses recent observed
    # velocity and forecast_7d to ≈ 0.
    if "Replenish Now" in grouped.groups:
        rep = grouped.get_group("Replenish Now").copy()
        proj = (rep["hist_velocity"].fillna(0) * 14)
        zero_mask = proj == 0
        proj.loc[zero_mask] = rep.loc[zero_mask, "forecast_7d"].fillna(0) * 2
        out["Replenish Now"] = float((proj * rep["unit_price"].fillna(0)).sum())

    # Revenue at risk for Clearance Risk: qty on hand × unit_price (the
    # full inventory value at risk of needing markdown).
    if "Clearance Risk" in grouped.groups:
        cl = grouped.get_group("Clearance Risk")
        out["Clearance Risk"] = float((cl["qty_on_hand_clean"] * cl["unit_price"]).sum())

    # Inventory tied up for Phase Out: qty on hand × unit_price.
    if "Phase Out" in grouped.groups:
        po = grouped.get_group("Phase Out")
        out["Phase Out"] = float((po["qty_on_hand_clean"] * po["unit_price"]).sum())

    # Healthy: book inventory value (informational, not a risk).
    if "Healthy" in grouped.groups:
        h = grouped.get_group("Healthy")
        out["Healthy"] = float((h["qty_on_hand_clean"] * h["unit_price"]).sum())

    return out


def fmt_money(x: float) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "—"
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e6:
        return f"{sign}${x/1e6:,.1f}M"
    if x >= 1e3:
        return f"{sign}${x/1e3:,.1f}K"
    return f"{sign}${x:,.0f}"


def fmt_count(x) -> str:
    if x is None:
        return "—"
    return f"{int(x):,}"


# ---------------------------------------------------------------------------
# Action recommendation strings
# ---------------------------------------------------------------------------

def recommended_action(quadrant: str, dos: float | None = None) -> str:
    if quadrant == "Replenish Now":
        if dos is not None and dos < 7:
            return "Place expedited reorder (DOS < 7 days)"
        return "Place reorder this week"
    if quadrant == "Clearance Risk":
        return "Apply markdown tier 1; review tier 2 in 14 days"
    if quadrant == "Phase Out":
        return "Do not replenish; let inventory drain"
    return "No action required"
