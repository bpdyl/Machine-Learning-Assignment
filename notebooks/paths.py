"""Path helpers shared across notebooks.

Resolves project root robustly whether a notebook is launched from
`notebooks/` or from the project root, so cells can simply do:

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

SALES_CSV: Path = DATA_DIR / "retail_sales_ml_apl.csv"
INVENTORY_CSV: Path = DATA_DIR / "retail_inventory_ml_apl.csv"

RANDOM_SEED: int = 42

if __name__ == "__main__":
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"SALES_CSV exists: {SALES_CSV.exists()} -> {SALES_CSV}")
    print(f"INVENTORY_CSV exists: {INVENTORY_CSV.exists()} -> {INVENTORY_CSV}")
