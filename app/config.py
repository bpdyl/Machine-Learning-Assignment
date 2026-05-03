"""Dashboard-wide constants: colour palette, paths, thresholds.

Edit here once; pages import from this module.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
FEATURES_DIR = OUTPUTS_DIR / "features"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# --- Quadrant palette (PRD §8.8) -----------------------------------------
# Healthy = green-600, Replenish Now = blue-600, Clearance Risk = orange-600,
# Phase Out = grey-600. WCAG-AA compliant on white.
QUADRANT_COLOURS: dict[str, str] = {
    "Healthy":         "#16a34a",
    "Replenish Now":   "#2563eb",
    "Clearance Risk":  "#ea580c",
    "Phase Out":       "#4b5563",
}

QUADRANT_ORDER: list[str] = ["Healthy", "Replenish Now", "Phase Out", "Clearance Risk"]

# Symbol per quadrant (so colour-blind users can still distinguish; PRD §8.8)
QUADRANT_SYMBOLS: dict[str, str] = {
    "Healthy":         "circle",
    "Replenish Now":   "diamond",
    "Clearance Risk":  "square",
    "Phase Out":       "x",
}

# --- PRD success thresholds ----------------------------------------------
PRD_TARGETS: dict[str, float] = {
    "macro_f1_primary":   0.78,
    "macro_f1_minimum":   0.65,
    "recall_primary":     0.80,
    "recall_minimum":     0.60,
    "stage1_pct_primary": 15.0,
    "stage1_pct_minimum": 10.0,
    "silhouette_primary": 0.45,
    "silhouette_minimum": 0.30,
}

# --- Quadrant interpretation strings -------------------------------------
# Phase Out semantics changed in the new_dataset branch: it is no longer the
# joint-event tie-breaker, but an intent flag (no receipt 180d AND no sale 60d).
QUADRANT_DESCRIPTIONS: dict[str, str] = {
    "Healthy":        "Inventory will sell through naturally. No action required.",
    "Replenish Now":  "Stocked-out in the next 14 days but the SKU is still operationally active. Place a replenishment order.",
    "Clearance Risk": "Will hit clearance status in the next 60 days. Apply markdown to accelerate sell-through.",
    "Phase Out":      "No restock in 180+ days AND no sales in 60+ days. The SKU is being phased out — let inventory drain.",
}

# --- Default selection ---------------------------------------------------
# Test window: 2026-01-01 → 2026-02-19 (50 days, weekly-sampled)
DEFAULT_AS_OF_DATE = "2026-02-18"
TEST_START_DATE = "2026-01-01"
TEST_END_DATE = "2026-02-19"

# --- Train/test boundaries (for time-series chart vlines) ----------------
TRAIN_END_DATE = "2025-12-31"

# --- Display constants ---------------------------------------------------
TOP_N_ACTION_TABLE = 15
PAGE_ICON = "I"  # used in browser tab title (no emojis)
APP_TITLE = "Inventory Risk Dashboard — Demo"
