"""Shared loaders for the anonymized Apparel cohort parquet.

The parquet ``data/sales_txn.parquet`` was written with most numeric columns
materialised as ``object`` dtype (strings) by the anonymization tool. This
loader does the dtype coercion + the four data-quality remediations identified
in the EDA review:

1. Clip ``LATEST_OH_QTY`` to ``[0, +inf)`` (current on-hand can't be negative).
2. Clip ``DISCOUNT_PCT`` to ``[0, 1]`` (out-of-range values come from returns).
3. Fill nulls in ``DAYS_SINCE_RECEIPT`` / ``DAYS_SINCE_SALE`` with a large
   sentinel (9999) so a "no prior receipt / sale" pair never qualifies as
   "recently restocked / sold".
4. Re-derive ``IS_PHASING_OUT`` from the corrected ``DAYS_SINCE_*`` columns
   using the (180, 60) threshold, replacing the 23%-base-rate raw flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paths import (
    PHASE_OUT_RECEIPT_DAYS,
    PHASE_OUT_SALE_DAYS,
    SALES_TXN_PARQUET,
)

INT_COLUMNS = ["QTY_SOLD", "QTY_ON_HAND", "LATEST_OH_QTY", "IS_RETURN"]
FLOAT_COLUMNS = [
    "SALES_AMT",
    "COGS",
    "DSC_AMT",
    "DISCOUNT_PCT",
    "STOCK_UNIT_COST_PRICE",
    "STOCK_UNIT_SELLING_PRICE",
    "DAYS_SINCE_RECEIPT",
    "DAYS_SINCE_SALE",
]
DATE_COLUMNS = ["TXN_DT", "LAST_RCPT_DT", "LAST_SOLD_DT"]

DAYS_SENTINEL = 9999.0  # "never happened" sentinel for null DAYS_SINCE_*


def load_sales_txn(remediate: bool = True) -> pd.DataFrame:
    """Load ``sales_txn.parquet`` with dtypes coerced and optional remediations.

    Parameters
    ----------
    remediate : bool, default True
        If True, apply the four data-quality fixes documented in the module
        docstring. Set to False if you need the raw values for an audit cell.
    """
    df = pd.read_parquet(SALES_TXN_PARQUET)

    for c in DATE_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    for c in INT_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in FLOAT_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    if not remediate:
        return df

    if "LATEST_OH_QTY" in df.columns:
        df["LATEST_OH_QTY"] = df["LATEST_OH_QTY"].clip(lower=0)

    if "DISCOUNT_PCT" in df.columns:
        df["DISCOUNT_PCT"] = df["DISCOUNT_PCT"].clip(lower=0.0, upper=1.0)

    for c in ("DAYS_SINCE_RECEIPT", "DAYS_SINCE_SALE"):
        if c in df.columns:
            df[c] = df[c].fillna(DAYS_SENTINEL)

    if {"DAYS_SINCE_RECEIPT", "DAYS_SINCE_SALE"}.issubset(df.columns):
        df["IS_PHASING_OUT"] = (
            (df["DAYS_SINCE_RECEIPT"] > PHASE_OUT_RECEIPT_DAYS)
            & (df["DAYS_SINCE_SALE"] > PHASE_OUT_SALE_DAYS)
        )

    df["IS_CLEARANCE"] = (df["STOCK_STATUS"] == "C").astype("int8")
    df["IS_PROMO"] = df["SALES_TYPE"].isin(["Promo", "Promo Return"]).astype("int8")
    df["NET_QTY"] = df["QTY_SOLD"]
    df["IS_RETURN"] = df["IS_RETURN"].astype("int8")
    df["IS_PHASING_OUT"] = df["IS_PHASING_OUT"].astype(bool)
    if "IS_AUDIT_ANOMALY" in df.columns:
        df["IS_AUDIT_ANOMALY"] = df["IS_AUDIT_ANOMALY"].astype(bool)

    df = df.sort_values(["STORE", "PRODUCT_NO", "TXN_DT"]).reset_index(drop=True)
    return df


def split_label(txn_dt: pd.Series, train_start: str, test_start: str, tail_start: str) -> pd.Series:
    """Return a categorical split label per row."""
    train_start_ts = pd.Timestamp(train_start)
    test_start_ts = pd.Timestamp(test_start)
    tail_start_ts = pd.Timestamp(tail_start)

    out = np.where(
        txn_dt < train_start_ts,
        "warmup",
        np.where(
            txn_dt < test_start_ts,
            "train",
            np.where(txn_dt < tail_start_ts, "test", "tail"),
        ),
    )
    return pd.Series(out, index=txn_dt.index, name="split", dtype="object")
