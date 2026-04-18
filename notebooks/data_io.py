"""Shared CSV loaders that handle the dataset's known edge cases.

The retail inventory CSV uses '9999-12-31' as the open-ended End Date sentinel,
which is outside pandas' default datetime64[ns] representable range
(roughly 1677-09-21 .. 2262-04-11). When pandas encounters such values it
falls back to keeping the entire column as `object` (strings), which breaks
all downstream date arithmetic.

This module loads the inventory with the sentinel clipped to 2099-12-31 — well
within the representable range and far enough in the future that no real
snapshot would ever overlap. The original sentinel rows can be recovered with
`is_open_ended_snapshot(df)`.
"""
from __future__ import annotations

import pandas as pd

from paths import INVENTORY_CSV, SALES_CSV

SENTINEL_RAW_VALUE: str = "9999-12-31"
SENTINEL_REPLACEMENT: pd.Timestamp = pd.Timestamp("2099-12-31")
SENTINEL_THRESHOLD: pd.Timestamp = pd.Timestamp("2099-01-01")


def load_sales() -> pd.DataFrame:
    """Load the sales CSV with Transaction Date parsed."""
    return pd.read_csv(SALES_CSV, parse_dates=["Transaction Date"])


def load_inventory() -> pd.DataFrame:
    """Load the inventory CSV with `9999-12-31` End Date sentinels clipped to 2099-12-31.

    `Start Date` parses cleanly. `End Date` is sentinel-aware: literals of
    `9999-12-31` are replaced before datetime parsing so the column ends up as
    proper `datetime64[ns]` instead of an object column.
    """
    df = pd.read_csv(INVENTORY_CSV, parse_dates=["Start Date"])
    df["End Date"] = df["End Date"].replace(
        SENTINEL_RAW_VALUE, SENTINEL_REPLACEMENT.strftime("%Y-%m-%d")
    )
    df["End Date"] = pd.to_datetime(df["End Date"])
    return df


def is_open_ended_snapshot(df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask indicating which rows had an open-ended End Date in the source."""
    return df["End Date"] >= SENTINEL_THRESHOLD
