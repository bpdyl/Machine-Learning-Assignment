"""Path helpers shared across notebooks (new_dataset branch).

Resolves project root robustly whether a notebook is launched from
``notebooks/`` or from the project root, so cells can simply do::

    from paths import DATA_DIR, OUTPUTS_DIR

without worrying about where the kernel was started.
"""
from __future__ import annotations

from pathlib import Path


def _find_project_root(start: Path) -> Path:
    """Walk up until we find a directory containing both `data/` and `outputs/`."""
    for candidate in [start, *start.parents]:
        if (candidate / "data").is_dir() and (candidate / "outputs").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root (no ancestor has both 'data/' and 'outputs/')."
    )


_HERE = Path(__file__).resolve().parent
PROJECT_ROOT: Path = _find_project_root(_HERE)

DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FEATURES_DIR: Path = OUTPUTS_DIR / "features"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"

# New single-parquet input (replaces v5's two-table CSV approach)
SALES_TXN_PARQUET: Path = DATA_DIR / "sales_txn.parquet"

# Random seed used everywhere
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Domain constants for the new (Apparel & Footwear) cohort
# ---------------------------------------------------------------------------

# Train / test / tail boundaries (PRD §6.5, recalibrated for 2.3-yr window)
# Total span : 2023-12-31 -> 2026-04-20 (~840 days)
# Warmup     : 2023-12-31 -> 2024-06-30 (~6 months for 90-day rolling features)
# Train      : 2024-07-01 -> 2025-12-31 (~18 months)
# Test       : 2026-01-01 -> 2026-02-19 (~50 days, observation window)
# Tail       : 2026-02-20 -> 2026-04-20 (~60 days, forward-window buffer for label derivation)
WARMUP_START = "2023-12-31"
TRAIN_START = "2024-07-01"
TEST_START = "2026-01-01"
TAIL_START = "2026-02-20"
DATA_END = "2026-04-20"

# Phase-Out thresholds (days)
# Tightened from raw 90/30 (which gave 23% base rate on this cohort)
# to 180/60 -> ~10-12% expected base rate
PHASE_OUT_RECEIPT_DAYS = 180
PHASE_OUT_SALE_DAYS = 60

# Forward windows for stockout / markdown labels
STOCKOUT_HORIZON_DAYS = 14
MARKDOWN_HORIZON_DAYS = 60

if __name__ == "__main__":
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"SALES_TXN_PARQUET exists: {SALES_TXN_PARQUET.exists()} -> {SALES_TXN_PARQUET}")
