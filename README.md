# Joint Stockout and Overstock Risk Classification in Retail Inventory

A three-stage machine learning pipeline that classifies every (Store, SKU) pair
into a 2x2 risk matrix -- **Healthy**, **Replenish Now**, **Clearance Risk**,
or **Phase Out** -- and surfaces the results through an interactive Streamlit
dashboard designed for operations executives.

| Stage | Algorithm | Purpose |
|-------|-----------|---------|
| 1 | L2-regularised Linear Regression (Ridge) | 7-day demand forecast + derived features (DOS, velocity, trend, variability) |
| 2 | K-Means (k=3) | Store segmentation into behavioural archetypes |
| 3 | Random Forest (4-class) | Outcome-based risk classification |

The pipeline achieves a **four-class macro-F1 of 0.796** (95% CI [0.775, 0.815])
and a **three-class macro-F1 of 0.774** (CI [0.753, 0.794], excluding the
algorithmically defined Phase Out class) on a held-out temporal test partition.

---

## Table of Contents

1. [Repository Layout](#repository-layout)
2. [Prerequisites](#prerequisites)
3. [Setup Instructions](#setup-instructions)
4. [Download the Dataset](#download-the-dataset)
5. [Running the Pipeline](#running-the-pipeline)
6. [Launching the Dashboard](#launching-the-dashboard)
7. [Quadrant Interpretation](#quadrant-interpretation)
8. [Headline Results](#headline-results)
9. [Comparative Analysis](#comparative-analysis)
10. [Reproducibility](#reproducibility)
11. [Troubleshooting](#troubleshooting)
12. [References](#references)

---

## Repository Layout

```
.
├── data/
│   └── sales_txn.parquet              Input dataset (download from Zenodo)
├── notebooks/
│   ├── data_io.py                     Shared data loader with quality remediations
│   ├── paths.py                       Path helpers and domain constants
│   ├── 00_eda.ipynb                   NB 00 — Exploratory Data Analysis
│   ├── 01_preprocessing.ipynb         NB 01 — Preprocessing and feature engineering
│   ├── 02_stage1_forecasting.ipynb    NB 02 — Stage 1: Demand forecasting
│   ├── 03_stage2_segmentation.ipynb   NB 03 — Stage 2: Store segmentation
│   ├── 04_stage3_classification.ipynb NB 04 — Stage 3: Risk classification
│   ├── 05_evaluation_hypothesis.ipynb NB 05 — Evaluation, bootstrap CIs, hypothesis tests
│   └── 06_comparative_analysis.ipynb  NB 06 — Comparative analysis of alternative models
├── outputs/
│   ├── features/                      Engineered feature parquets and CSVs
│   ├── predictions/                   Model predictions (parquet + JSON)
│   ├── models/                        Fitted models (joblib)
│   ├── metrics/                       JSON metrics from each stage
│   └── figures/                       Generated PNG plots (EDA, evaluation, comparative)
├── app/
│   ├── app.py                         Dashboard entry point (Page 1 — Executive Summary)
│   ├── config.py                      Colours, paths, thresholds
│   ├── helpers.py                     Cached loaders and shared utilities
│   └── pages/
│       ├── 2_Store_Explorer.py        Page 2 — Store-level view
│       ├── 3_SKU_Deep_Dive.py         Page 3 — Individual SKU analysis
│       ├── 4_Model_Performance.py     Page 4 — Metrics, CIs, hypothesis tests
│       └── 5_Model_Comparison.py      Page 5 — Comparative analysis results
├── reports/
│   ├── joint_inventory_risk_paper.tex Final IEEE conference paper (LaTeX)
│   ├── IEEE-conference-template-062824.tex  Template reference
│   └── figures/                       Paper figures (PNGs)
├── proposal_v5.tex                    Assignment proposal
├── ml_assignment_prd.md               Product requirement document
├── ml_assignment_summary.md           Technical handoff document
├── data_trimming_strategy.md          Data cohort selection rationale
├── requirements.txt                   Python dependencies
└── .gitignore
```

---

## Prerequisites

- **Python 3.10+** (tested with Python 3.12)
- **pip** (comes with Python)
- **Git** (to clone the repository)
- **8 GB RAM minimum** (16 GB recommended for NB 04 and NB 06)
- **~2 GB disk space** for the dataset, virtual environment, and generated outputs

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/inventory-risk-ml.git
cd inventory-risk-ml
```

> The active branch is `new_dataset`. If you checked out `main`, switch with:
> `git checkout new_dataset`

### 2. Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Windows (Git Bash / MSYS2):**
```bash
python -m venv .venv
source .venv/Scripts/activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs: pandas, numpy, pyarrow, scikit-learn, imbalanced-learn,
matplotlib, seaborn, jupyterlab, streamlit, plotly, joblib, tqdm, and their
transitive dependencies.

---

## Download the Dataset

The input data file `data/sales_txn.parquet` is not included in the repository
due to its size. Download it from Zenodo:

**DOI:** [https://doi.org/10.5281/zenodo.19784493](https://doi.org/10.5281/zenodo.19784493)

After downloading, place the file at:

```
data/sales_txn.parquet
```

Verify it is in the right location:

```bash
python -c "from pathlib import Path; p = Path('data/sales_txn.parquet'); print(f'Found: {p.exists()}, Size: {p.stat().st_size / 1e6:.1f} MB' if p.exists() else 'NOT FOUND')"
```

The file is approximately 491,857 rows x 23 columns covering 29 stores,
338 SKUs, and ~2.3 years (2023-12-31 to 2026-04-20) of Apparel & Footwear
retail transactions.

---

## Running the Pipeline

Notebooks must be run **sequentially** because each one depends on artefacts
produced by the preceding notebooks. Open them in JupyterLab and execute all
cells top-to-bottom, or use the command-line method.

### Option A: Interactive (JupyterLab)

```bash
jupyter lab notebooks/
```

Run each notebook in order by opening it and selecting **Run > Run All Cells**:

| Order | Notebook | What it does | Approx. runtime |
|-------|----------|--------------|-----------------|
| 1 | `00_eda.ipynb` | Exploratory data analysis: distributions, base rates, signal checks | 1 min |
| 2 | `01_preprocessing.ipynb` | Densify daily grain, engineer lag/rolling/trailing features, temporal split | 3 min |
| 3 | `02_stage1_forecasting.ipynb` | Train Ridge regression (dense pairs) and per-pair mean (sparse pairs) for 7-day demand | 2 min |
| 4 | `03_stage2_segmentation.ipynb` | K-Means store clustering on 6 features, 9-strata baseline | 1 min |
| 5 | `04_stage3_classification.ipynb` | Weekly observation sampling, target encoding, Random Forest 4-class with RandomizedSearchCV | 5 min |
| 6 | `05_evaluation_hypothesis.ipynb` | Bootstrap CIs, permutation importance, threshold sweep, H1/H2/H3 hypothesis tests | 3 min |
| 7 | `06_comparative_analysis.ipynb` | Head-to-head comparison of 6 regressors, 5 segmenters, 6 classifiers | 25 min |

**Total end-to-end: approximately 40 minutes** on a 16 GB laptop.

### Option B: Command-line batch execution

```bash
cd notebooks
jupyter nbconvert --to notebook --execute 00_eda.ipynb                   --output 00_eda.ipynb                   --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute 01_preprocessing.ipynb         --output 01_preprocessing.ipynb         --ExecutePreprocessor.timeout=900
jupyter nbconvert --to notebook --execute 02_stage1_forecasting.ipynb    --output 02_stage1_forecasting.ipynb    --ExecutePreprocessor.timeout=900
jupyter nbconvert --to notebook --execute 03_stage2_segmentation.ipynb   --output 03_stage2_segmentation.ipynb   --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute 04_stage3_classification.ipynb --output 04_stage3_classification.ipynb --ExecutePreprocessor.timeout=2400
jupyter nbconvert --to notebook --execute 05_evaluation_hypothesis.ipynb --output 05_evaluation_hypothesis.ipynb --ExecutePreprocessor.timeout=2400
jupyter nbconvert --to notebook --execute 06_comparative_analysis.ipynb  --output 06_comparative_analysis.ipynb  --ExecutePreprocessor.timeout=7200
```

### What each notebook produces

After a successful run, the `outputs/` directory will contain:

```
outputs/
├── features/
│   ├── daily_store_sku.parquet        Full preprocessed daily grain
│   ├── preprocessing_report.json      Preprocessing stats
│   ├── store_features.csv             6-feature store profiles
│   └── classification_features.parquet Stage 3 feature matrix
├── predictions/
│   ├── demand_forecasts.parquet       Stage 1 forecasts
│   ├── store_clusters.csv             Stage 2 cluster assignments
│   ├── risk_predictions.parquet       Stage 3 risk quadrant predictions
│   └── label_distribution.json        Class distribution summary
├── models/
│   ├── demand_model_dense.joblib      Fitted Ridge model
│   ├── demand_model_sparse.joblib     Fitted sparse-arm model
│   ├── kmeans_model.joblib            Fitted K-Means
│   ├── scaler_stores.joblib           StandardScaler for store features
│   ├── rf_classifier.joblib           Fitted Random Forest
│   └── target_encoders.joblib         Bayesian target encoders
├── metrics/
│   ├── eda_summary.json               EDA statistics
│   ├── stage1_metrics.json            Forecasting RMSE and lift
│   ├── stage2_metrics.json            Silhouette scores and centroids
│   ├── stage3_metrics.json            Classification report, bootstrap CIs, threshold sweep
│   ├── hypothesis_tests.json          H1, H2, H3 test results
│   └── comparative_analysis.json      NB 06 candidate model results
└── figures/
    ├── eda/                           EDA plots
    ├── preprocessing/                 Split counts, density tiers
    ├── stage1/                        RMSE comparison
    ├── stage2/                        PCA scatter, silhouette, centroids
    ├── stage3/                        Confusion matrix, feature importance
    ├── evaluation/                    Bootstrap, threshold sweep, hypothesis tests
    └── comparative/                   Stage 1/2/3 candidate comparison charts
```

---

## Launching the Dashboard

After all notebooks have been run (at minimum NB 00 through NB 05; NB 06 is
needed for Page 5):

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

The dashboard has five pages:

| Page | Name | What it shows |
|------|------|---------------|
| 1 | **Executive Summary** | Date selector, KPI cards for each quadrant, risk distribution donut, ranked action tables |
| 2 | **Store Explorer** | Per-store inventory posture, cluster metadata, 2x2 scatter plot, radar chart |
| 3 | **SKU Deep Dive** | Demand/inventory time series, forecast overlay, quadrant probability history, feature snapshot |
| 4 | **Model Performance** | Confusion matrix, per-class metrics, bootstrap CIs, permutation importance, H1/H2/H3 results |
| 5 | **Model Comparison** | Head-to-head results from NB 06 for all three pipeline stages |

The dashboard is **read-only** -- it loads pre-computed artefacts from `outputs/`
and never retrains models or modifies data. If a page shows a "file not found"
error, run the corresponding notebook to generate the missing artefact.

---

## Quadrant Interpretation

| Quadrant | Inventory Signal | Demand Signal | Recommended Action |
|----------|-----------------|---------------|-------------------|
| **Healthy** | Sufficient | Stable or rising | No action needed |
| **Replenish Now** | Low (stockout within 14 days) | Active | Place replenishment order |
| **Clearance Risk** | Adequate | Clearance expected within 60 days | Apply markdown to accelerate sell-through |
| **Phase Out** | No restock in 180+ days, no sale in 60+ days | Inactive | Do not replenish; let inventory drain |

Labels are **outcome-based**: they are derived from actual future events (did a
stockout actually occur? did a clearance sale actually happen?) rather than from
deterministic rules on input features, which avoids target leakage.

---

## Headline Results

| Metric | Value |
|--------|-------|
| Stage 1: Dense-pair RMSE reduction vs baseline | 36.1% |
| Stage 2: Silhouette score (k=3) | 0.508 |
| Stage 3: Four-class macro-F1 | 0.796 (CI [0.775, 0.815]) |
| Stage 3: Three-class macro-F1 (excl. Phase Out) | 0.774 (CI [0.753, 0.794]) |
| Stage 3: Replenish Now recall (default threshold) | 0.27 (best at tau=0.30: 0.36) |

---

## Comparative Analysis

NB 06 benchmarks the chosen algorithm at each stage against course-catalogue
alternatives under a fair, identical search budget:

| Stage | Chosen Model | Runner-Up | Gap |
|-------|-------------|-----------|-----|
| 1 (Regression) | Ridge (RMSE 0.375, +36.1% lift) | Random Forest (RMSE 0.374) | 0.001 RMSE |
| 2 (Clustering) | K-Means k=3 (sil. 0.508) | Agglomerative (sil. 0.569) | K-Means preferred for downstream interpretability |
| 3 (Classification) | Random Forest (F1 0.792) | Decision Tree (F1 0.744) | Non-overlapping bootstrap CIs |

---

## Reproducibility

- All randomness is controlled by `random_state=42` (defined in `notebooks/paths.py`).
- Each notebook contains a metadata cell stating its purpose, inputs, outputs, and
  expected runtime.
- Running NB 00 through NB 06 twice in fresh kernels produces identical JSON
  metrics and equivalent model/prediction files.
- The temporal train/test/tail split is date-based and deterministic:
  - Warmup: 2023-12-31 to 2024-06-30
  - Train: 2024-07-01 to 2025-12-31
  - Test: 2026-01-01 to 2026-02-19
  - Tail: 2026-02-20 to 2026-04-20 (forward-window buffer only)

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `FileNotFoundError: data/sales_txn.parquet` | Download the dataset from [Zenodo](https://doi.org/10.5281/zenodo.19784493) and place it in `data/` |
| `ModuleNotFoundError` for any package | Activate your virtual environment and run `pip install -r requirements.txt` |
| Notebook kernel dies during NB 04 or NB 06 | These are memory-intensive. Close other applications and ensure at least 8 GB RAM is available |
| Dashboard shows "Cannot load file" | Run the corresponding notebook first to generate the missing output artefact |
| `KeyError` on a column name | Ensure you are on the `new_dataset` branch (`git checkout new_dataset`). Column names differ between branches |
| JupyterLab not found | Run `pip install jupyterlab` inside the virtual environment |
| Streamlit port already in use | Run `streamlit run app/app.py --server.port 8502` to use an alternative port |

---

## References

- **Dataset:** [Retail Transactions and Stocks Data](https://doi.org/10.5281/zenodo.19784493) on Zenodo
- **Proposal:** `proposal_v5.tex` in this repository
- **Final Paper:** `reports/joint_inventory_risk_paper.tex` (IEEE conference format)
- **Technical Summary:** `ml_assignment_summary.md` for detailed pipeline decisions and caveats
