"""Cached data loaders and utility functions for the dashboard.

Single source-of-truth for I/O. Pages import from here; they never load
artefacts directly. All loaders use ``@st.cache_data`` (data) or
``@st.cache_resource`` (mutable objects like fitted models).

This module bridges the new_dataset-branch column convention (uppercase,
no spaces — ``STORE``, ``PRODUCT_NO``, ``TXN_DT`` …) back to the legacy
v5 names (``Store``, ``Product No``, ``Transaction Date`` …) that the
existing dashboard pages expect, so the pages can stay unchanged.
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
# Schema-translation layer (new_dataset branch ↔ legacy dashboard names)
# ---------------------------------------------------------------------------
NEW_TO_LEGACY: dict[str, str] = {
    "TXN_DT": "Transaction Date",
    "STORE": "Store",
    "PRODUCT_NO": "Product No",
    "PRODUCT_DIVISION": "Product Division",
    "PRODUCT_CATEGORY": "Product Category",
    "PRODUCT_SUBCATEGORY": "Product Subcategory",
    "PRODUCT_SEGMENT": "Product Segment",
    "QTY_SOLD": "Qty Sold",
    "QTY_ON_HAND": "qty_on_hand_clean",
    "SALES_AMT": "net_revenue",
    "DSC_AMT": "discount_amount",
    "DISCOUNT_PCT": "discount_pct",
    "STOCK_UNIT_SELLING_PRICE": "Stock Unit Selling Price",
    "STOCK_UNIT_COST_PRICE": "Stock Unit Cost Price",
    "STOCK_STATUS": "stock_status",
    "SALES_TYPE": "sales_type",
    "IS_RETURN": "is_return",
    "IS_PROMO": "is_promo",
    "IS_CLEARANCE": "is_clearance",
    "IS_PHASING_OUT": "is_phasing_out",
    "IS_AUDIT_ANOMALY": "is_audit_anomaly",
    "NET_QTY": "net_qty",
    "LATEST_OH_QTY": "latest_oh_qty",
    "DAYS_SINCE_RECEIPT": "days_since_receipt",
    "DAYS_SINCE_SALE": "days_since_sale",
    # Stage-3 outputs
    "predicted_label": "predicted_quadrant",
    "risk_label": "actual_quadrant",
    # Stage-2 cluster column was renamed in the new build_nb03.py
    "cluster": "cluster_label",
}

# Class-name → snake-case probability column suffix
_PROB_SUFFIX: dict[str, str] = {
    "Healthy": "healthy",
    "Replenish Now": "replenish_now",
    "Clearance Risk": "clearance_risk",
    "Phase Out": "phase_out",
}


def _translate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename new_dataset columns to legacy names in-place and return df."""
    rename_map = {k: v for k, v in NEW_TO_LEGACY.items() if k in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)
    # Probability column rename: "prob_Replenish Now" -> "prob_replenish_now"
    prob_renames = {}
    for col in list(df.columns):
        if col.startswith("prob_") and col[5:] in _PROB_SUFFIX:
            prob_renames[col] = f"prob_{_PROB_SUFFIX[col[5:]]}"
    if prob_renames:
        df = df.rename(columns=prob_renames)
    return df


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _sku_dimensions() -> pd.DataFrame:
    """Per-(Store, SKU) dimension lookup (Division, Category, Subcategory).

    Pulled from `daily_store_sku.parquet` because the new_dataset
    `risk_predictions.parquet` does not embed product hierarchy columns.
    Used by `load_predictions` to enrich predictions for the dashboard.
    """
    cols = ["STORE", "PRODUCT_NO", "PRODUCT_DIVISION",
            "PRODUCT_CATEGORY", "PRODUCT_SUBCATEGORY"]
    df = pd.read_parquet(FEATURES_DIR / "daily_store_sku.parquet", columns=cols)
    df = _translate_columns(df)
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)
    return df.drop_duplicates(subset=["Store", "Product No"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    """Risk predictions for the test window, enriched with SKU dimensions."""
    path = PREDICTIONS_DIR / "risk_predictions.parquet"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB 04 first.")
        st.stop()
    df = pd.read_parquet(path)
    df = _translate_columns(df)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)
    dims = _sku_dimensions()
    df = df.merge(dims, on=["Store", "Product No"], how="left")
    return df


@st.cache_data(show_spinner=False)
def load_demand_forecasts(
    columns: Optional[list[str]] = None,
    store: Optional[str] = None,
    sku: Optional[str] = None,
) -> pd.DataFrame:
    """Daily forecasts. Always pass either a `store` or `sku` filter when
    calling per-page; only Page 1's KPI logic loads the full file."""
    path = PREDICTIONS_DIR / "demand_forecasts.parquet"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB 02 first.")
        st.stop()
    # If the caller asked for legacy column names, map them back to the
    # new_dataset names before calling pyarrow's column projection.
    legacy_to_new = {v: k for k, v in NEW_TO_LEGACY.items()}
    new_columns = None
    if columns is not None:
        new_columns = [legacy_to_new.get(c, c) for c in columns]
        # `forecast_daily` is a derived column; map to `velocity` since
        # forecast_daily = forecast_7d / 7 = velocity by construction.
        new_columns = ["velocity" if c == "forecast_daily" else c
                       for c in new_columns]
        new_columns = list(dict.fromkeys(new_columns))  # dedupe, keep order
    df = pd.read_parquet(path, columns=new_columns)
    df = _translate_columns(df)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)
    if "velocity" in df.columns and "forecast_daily" not in df.columns:
        df["forecast_daily"] = df["velocity"]
    if store is not None:
        df = df[df["Store"] == str(store)]
    if sku is not None:
        df = df[df["Product No"] == str(sku)]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_store_clusters() -> pd.DataFrame:
    df = pd.read_csv(PREDICTIONS_DIR / "store_clusters.csv")
    df = _translate_columns(df)
    df["Store"] = df["Store"].astype(str)
    if "total_revenue" not in df.columns and "mean_weekly_volume" in df.columns:
        df["total_revenue"] = float("nan")
    return df


@st.cache_data(show_spinner=False)
def load_store_features() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_DIR / "store_features.csv")
    df = _translate_columns(df)
    df["Store"] = df["Store"].astype(str)
    rename_aliases = {
        "mean_weekly_volume": "mean_weekly_sales",
        "velocity_sd": "velocity_std",
        "promo_lift": "promo_lift_ratio",
    }
    df = df.rename(columns={k: v for k, v in rename_aliases.items() if k in df.columns})
    return df


@st.cache_data(show_spinner=False)
def load_classification_features() -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_DIR / "classification_features.parquet")
    df = _translate_columns(df)
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    return df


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
def load_comparative_analysis() -> dict:
    """Per-stage candidate-vs-chosen results from NB 06."""
    path = METRICS_DIR / "comparative_analysis.json"
    if not path.exists():
        st.error(f"Cannot load `{path}`. Run NB 06 first.")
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
    df = _translate_columns(df)
    df["Store"] = df["Store"].astype(str)
    df["Product No"] = df["Product No"].astype(str)
    df = df[(df["Store"] == str(store)) & (df["Product No"] == str(sku))].copy()
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    return df.sort_values("Transaction Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pre-aggregated helpers (cached separately for speed)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def latest_prices_by_pair() -> pd.DataFrame:
    """Per-pair latest unit selling and cost prices.

    Three-tier resolution:
      1. Most recent inventory snapshot row with positive selling price.
      2. Most recent realised sale price (= net_revenue / net_qty when sold).
      3. Falls back to 0 only when neither signal exists for the pair.
    """
    cols = ["STORE", "PRODUCT_NO", "TXN_DT",
            "STOCK_UNIT_SELLING_PRICE", "STOCK_UNIT_COST_PRICE",
            "NET_QTY", "SALES_AMT"]
    df = pd.read_parquet(FEATURES_DIR / "daily_store_sku.parquet", columns=cols)
    df = _translate_columns(df)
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
    (``qty_on_hand_clean > 0``). Captures pre-stockout demand baseline so that
    Replenish-Now items with zero recent observed demand still get a non-zero
    "Lost-sales risk" KPI."""
    cols = ["STORE", "PRODUCT_NO", "QTY_ON_HAND", "NET_QTY"]
    df = pd.read_parquet(FEATURES_DIR / "daily_store_sku.parquet", columns=cols)
    df = _translate_columns(df)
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

    stage1_cols = ["Store", "Product No", "Transaction Date",
                   "qty_on_hand_clean", "forecast_7d", "DOS", "velocity",
                   "trend_ratio", "variability"]
    feats = load_demand_forecasts(columns=stage1_cols)
    feats = feats[feats["Transaction Date"] == pd.to_datetime(as_of_date)]

    merged = preds.merge(feats, on=["Store", "Product No", "Transaction Date"],
                         how="left", suffixes=("", "_fc"))
    for c in ["DOS", "velocity", "trend_ratio", "variability", "forecast_7d",
              "qty_on_hand_clean"]:
        if c in merged.columns and f"{c}_fc" in merged.columns:
            merged[c] = merged[c].fillna(merged[f"{c}_fc"])
            merged = merged.drop(columns=[f"{c}_fc"])

    merged = merged.merge(latest_prices_by_pair(),
                          on=["Store", "Product No"], how="left")
    merged = merged.merge(historical_velocity_by_pair(),
                          on=["Store", "Product No"], how="left")
    return merged.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def available_test_dates() -> list[pd.Timestamp]:
    return sorted(load_predictions()["Transaction Date"].unique())


@st.cache_data(show_spinner=False)
def available_divisions() -> list[str]:
    if "Product Division" not in load_predictions().columns:
        return ["Apparel & Footwear"]
    return sorted(load_predictions()["Product Division"].unique())


@st.cache_data(show_spinner=False)
def available_stores() -> list[str]:
    return sorted(load_predictions()["Store"].astype(str).unique())


# ---------------------------------------------------------------------------
# Per-instance feature contribution ("Why" chip)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def feature_importance_lookup() -> pd.DataFrame:
    """Two-column dataframe (feature, importance). Permutation importance from
    NB 05 takes precedence; falls back to MDI from NB 04 if absent.

    NB 05 stores permutation as ``{"mean": {feat: val}, "std": {...}}``;
    NB 04 stores MDI as ``{feat: val}``. We unify both to the long form.
    """
    s3 = load_metrics(3)
    perm = s3.get("permutation_importance")
    if isinstance(perm, dict) and "mean" in perm:
        rows = [{"feature": k, "importance": v} for k, v in perm["mean"].items()]
    elif isinstance(perm, list):
        rows = []
        for r in perm:
            f = r.get("feature")
            v = r.get("importance_mean") or r.get("importance")
            if f is not None and v is not None:
                rows.append({"feature": f, "importance": v})
    else:
        mdi = s3.get("feature_importance_mdi") or s3.get("feature_importance") or {}
        rows = [{"feature": k, "importance": v} for k, v in mdi.items()]
    return (pd.DataFrame(rows)
            .sort_values("importance", ascending=False)
            .reset_index(drop=True))


@st.cache_data(show_spinner=False)
def explain_prediction(store: str, sku: str, as_of_date: pd.Timestamp,
                       top_n: int = 2) -> list[dict]:
    """Return the top-N contributing features for a single (Store, SKU, Date)
    prediction. Contribution = z-scored |feature_value| × global_importance,
    normalised."""
    feats = load_classification_features()
    row = feats[(feats["Store"] == str(store)) &
                (feats["Product No"] == str(sku)) &
                (feats["Transaction Date"] == pd.to_datetime(as_of_date))]
    if row.empty:
        return []

    importance_df = feature_importance_lookup()
    if importance_df.empty:
        return []
    importance = importance_df.set_index("feature")["importance"].to_dict()
    feat_cols = [c for c in importance if c in row.columns]
    if not feat_cols:
        return []

    test_pop = feats[feats["split"] == "test"][feat_cols]
    means = test_pop.mean()
    stds = test_pop.std().replace(0, 1)

    contribs = []
    for col in feat_cols:
        try:
            val = float(row.iloc[0][col])
        except (TypeError, ValueError):
            continue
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

    if "Replenish Now" in grouped.groups:
        rep = grouped.get_group("Replenish Now").copy()
        proj = (rep.get("hist_velocity", pd.Series(0, index=rep.index)).fillna(0) * 14)
        zero_mask = proj == 0
        proj.loc[zero_mask] = rep.loc[zero_mask, "forecast_7d"].fillna(0) * 2
        out["Replenish Now"] = float((proj * rep["unit_price"].fillna(0)).sum())

    if "Clearance Risk" in grouped.groups:
        cl = grouped.get_group("Clearance Risk")
        out["Clearance Risk"] = float((cl["qty_on_hand_clean"] * cl["unit_price"]).sum())

    if "Phase Out" in grouped.groups:
        po = grouped.get_group("Phase Out")
        out["Phase Out"] = float((po["qty_on_hand_clean"] * po["unit_price"]).sum())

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
        return "Apply markdown; review again in 14 days"
    if quadrant == "Phase Out":
        return "Do not replenish; let inventory drain"
    return "No action required"
