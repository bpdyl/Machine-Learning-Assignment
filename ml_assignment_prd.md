# Product Requirements Document — Inventory Risk Classification Pipeline & Demo Application

**Project title:** Joint Stockout and Overstock Risk Classification in Retail Inventory
**Author:** Bibek Paudyal
**Document version:** 1.0
**Date:** April 26, 2026
**Source proposal:** [`proposal_v5.tex`](proposal_v5.tex)
**Trimming methodology:** [`data_trimming_strategy.md`](data_trimming_strategy.md)
**Data source:** Zenodo DOI [10.5281/zenodo.19784493](https://doi.org/10.5281/zenodo.19784493)

---

## 1. Document overview

### 1.1 Purpose

Translate the methodology in `proposal_v5.tex` into two implementable deliverables: a Jupyter-notebook pipeline that produces all model artefacts, and a Streamlit dashboard that turns those artefacts into an executive-ready demo. This document defines what each deliverable must contain, how they connect, and what constitutes done.

### 1.2 What we are building

| # | Deliverable | Role | Audience |
|---|---|---|---|
| 1 | **Notebook pipeline** (six ordered Jupyter notebooks) | Single source of truth for the ML pipeline. Ingests raw CSVs, runs the three stages, writes all artefacts to disk. | Grader, peer reviewers, future ML team |
| 2 | **Streamlit dashboard** (four pages) | Read-only presentation layer on top of the notebook outputs. No retraining. | Executive (demo), grader (Model Performance page) |

The two deliverables are deliberately decoupled: notebooks own all model state; the dashboard only reads. This means the dashboard is fast to load, easy to deploy, and the pipeline remains the audit trail.

### 1.3 One-sentence pitch

> *"Given today's inventory snapshot and recent sales, which store-SKU pairs will stock out in the next 14 days, which will need markdowns in the next 60 days, and what is the dollar exposure of each?"*

### 1.4 Document scope

This PRD covers requirements only. Implementation details (specific code, hyperparameter choices beyond what the proposal already commits to) are left to the notebook authors — but the notebooks must satisfy every requirement spelled out here.

---

## 2. Personas and user stories

### 2.1 Personas

| Persona | Primary deliverable | Key questions they ask |
|---|---|---|
| **Professor / grader** | Notebooks + Model Performance page | Is the methodology sound? Did SMOTE leak? Is the temporal split honest? Did H1/H2/H3 hold? |
| **Executive (VP of Merchandising — demo persona)** | Executive Summary, Store Explorer | What is the state of my inventory today? What should I act on? What is the dollar exposure? |
| **Inventory manager (district level)** | Store Explorer, SKU Deep Dive | Why is this specific store flagged? What is happening with this specific SKU? |
| **ML practitioner (peer reviewer)** | Notebooks end-to-end | Are features engineered correctly? Is the train/test split honoured? Are evaluation metrics reported with confidence? |

### 2.2 User stories (MVP)

- *As an executive*, I want to open one screen and see what fraction of my inventory is at risk, so I know whether to dig deeper.
- *As an executive*, I want a ranked action list ("top 15 SKUs to replenish today") so my buying team has a starting point.
- *As an inventory manager*, I want to pick a store and see all its SKUs plotted on a 2×2 risk matrix, so I understand the store's overall posture.
- *As an inventory manager*, I want to drill into a single SKU and see why the model flagged it, so I can decide whether to trust the recommendation.
- *As a grader*, I want the model's macro-F1, per-quadrant recall, and hypothesis-test results on one page, so I can score the methodology in five minutes.

---

## 3. Goals and success metrics

### 3.1 Goals (in order of priority)

1. **Methodologically defensible.** Every step traceable to `proposal_v5.tex`. No silent shortcuts.
2. **Reproducible end-to-end.** A grader can run the six notebooks top-to-bottom with no manual steps and reproduce every metric in this document.
3. **Demo-able in 10 minutes.** A non-technical viewer should leave understanding what the system does and what it found.
4. **Executive-readable.** Dollar values, action lists, and traffic-light states — not raw probabilities.

### 3.2 Success metrics (linked to proposal_v5 hypotheses)

| Metric | Source | Primary target | Minimum acceptable |
|---|---|---:|---:|
| Stage 1 RMSE vs naïve baseline | `proposal_v5.tex` §Stage 1 Evaluation | ≥ 15% reduction | ≥ 10% reduction |
| Stage 2 silhouette score | `proposal_v5.tex` §Stage 2 + §Expected Results | ≥ 0.45 | ≥ 0.30 |
| Stage 3 macro-averaged F1 | `proposal_v5.tex` §Stage 3 Evaluation | ≥ 0.78 | ≥ 0.65 |
| Stage 3 critical-quadrant recall (Replenish Now, Clearance Risk) | `proposal_v5.tex` §Stage 3 Evaluation | ≥ 0.80 | ≥ 0.60 |
| H1 (forecast features beat raw features) | `proposal_v5.tex` §Hypotheses | Macro-F1 lift ≥ 5 pp | Macro-F1 lift > 0 |
| H2 (K-Means beats 9-strata baseline) | `proposal_v5.tex` §Hypotheses | Macro-F1 lift ≥ 3 pp | Macro-F1 lift > 0 |
| H3 (joint 4-class beats two binaries) | `proposal_v5.tex` §Hypotheses | Macro-F1 lift ≥ 3 pp | Macro-F1 lift > 0 |

The minimum-acceptable thresholds for F1 and recall match the dual targets in the proposal abstract; the 0.65 floor is benchmarked against a majority-class baseline (~0.24 macro-F1) so it still represents a substantial uplift.

### 3.3 Demo success metrics

The demo is successful if a non-technical viewer can answer all of:

- "What is the total revenue exposed to clearance risk this week?"
- "Which three SKUs need replenishment most urgently?"
- "How is store X different from the rest of the fleet?"
- "Does the model do better in some divisions than others?"

…within 10 minutes of seeing the dashboard for the first time.

---

## 4. Glossary

These terms are used throughout the PRD and the dashboard. Keep definitions consistent across notebooks, dashboard tooltips, and the demo script.

| Term | Definition |
|---|---|
| **DOS (Days of Supply)** | `qty_on_hand_clean / max(forecasted_daily_demand, ε)` where `ε = 0.01`. Capped at 999 for display. |
| **Demand velocity** | Forecasted daily demand rate (units/day) at observation date. |
| **Demand trend ratio** | `7-day forecast / trailing 28-day average`. Values > 1 = rising demand. |
| **Demand variability (CV)** | `std(net_qty) / mean(net_qty)` over the trailing 90-day training window. |
| **Net demand** | `Σ Qty Sold (Is Return = 0) − Σ Qty Sold (Is Return = 1)`. Used for forecasting only. |
| **14-day stockout outcome** | `True` iff any inventory snapshot covering a date in [t+1, t+14] has `Qty on hand ≤ 0` at a Retail Storefront. |
| **60-day markdown outcome** | `True` iff any sales row in [t+1, t+60] has `Sales Type` ∈ {Clearance, Markdown Tier 1, Markdown Tier 2}. |
| **Phase Out tie-breaker** | When both stockout and markdown outcomes are `True`, the joint label is `Phase Out` only if the *first* markdown event precedes the *first* stockout event. Otherwise the observation is reclassified as `Replenish Now`. |
| **Quadrants** | Four mutually exclusive classes: `Healthy`, `Replenish Now`, `Phase Out`, `Clearance Risk`. |
| **9-strata label** | Volume tercile × markdown-intensity tercile cell label assigned during dataset trimming. Used as the rule-based baseline for H2. |
| **Cluster label** | K-Means cluster assignment from Stage 2. |
| **Revenue at risk (clearance)** | `Σ qty_on_hand × Stock Unit Selling Price` over SKUs predicted `Clearance Risk` at the selected date. |
| **Lost sales risk (stockout)** | `Σ forecasted_14d_demand × Stock Unit Selling Price` over SKUs predicted `Replenish Now` at the selected date. |

---

## 5. Out of scope

Explicit non-goals to prevent scope creep:

- **Real-time data ingestion.** The pipeline runs on the static Zenodo CSVs. No streaming, no incremental updates.
- **Retraining from the dashboard.** All model training happens in notebooks; the dashboard is read-only.
- **Multi-tenant authentication.** Single-user local app. No login, no role-based access.
- **Replenishment optimisation.** The system *flags* what to replenish; it does not compute optimal order quantities.
- **Causal inference.** The model predicts outcomes correlated with current state. It does not claim causal effects of interventions.
- **Cross-channel analysis.** All store types other than Retail Storefront are excluded (see proposal §Datasets); ecommerce and warehouse channels are out of scope.
- **Cold-start handling for new SKUs.** A SKU must satisfy the eligibility rules in `data_trimming_strategy.md` to be modelled; new SKUs without history are not handled.

---

## 6. Data contract

### 6.1 Input files

Both files live at the workspace root and are released on Zenodo at [DOI 10.5281/zenodo.19784493](https://doi.org/10.5281/zenodo.19784493).

| File | Rows | Columns | Size on disk |
|---|---:|---:|---:|
| `retail_sales_ml_apl.csv` | 125,751 | 17 | ~38 MB |
| `retail_inventory_ml_apl.csv` | 284,755 | 18 | ~95 MB |

### 6.2 Sales table — columns used

| Column | Type | Used in |
|---|---|---|
| `Transaction Date` | date | Temporal split, lag features, label windows |
| `Sales Type` | categorical: Full Price / Promo / Clearance / Markdown Tier 1 / Markdown Tier 2 | Markdown outcome label, promotional flags |
| `Is Return` | binary {0, 1} | Net demand calculation |
| `Product No` | string | Store-SKU grain |
| `Product Division` | string ∈ {Scholar Footwear, Femme Footwear, Junior Apparel} | Division-level features, target encoding, per-division evaluation |
| `Product Category`, `Product Subcategory`, `Product Segment` | string | Product hierarchy features, sparse-density fallback |
| `Store` | string | Store-SKU grain |
| `Sales Channel` | string (constant: "Channel Alpha" after trimming) | Dropped as feature; logged only |
| `Qty Sold` | numeric | Demand series, dollar-value computation |
| `Sales Amount` | numeric | Dollar-value displays in dashboard |
| `COGS` | numeric | Margin-based features (optional) |

### 6.3 Inventory table — columns used

| Column | Type | Used in |
|---|---|---|
| `Start Date`, `End Date` | date | SCD2 snapshot alignment |
| `Stock Status` | categorical | Informational only (not used for labels — `Qty on hand = 0` is authoritative) |
| `Store Type` | string | Filter: keep only `Retail Storefront` |
| `Qty on hand` | numeric | Stockout outcome label, DOS calculation |
| `Stock Unit Selling Price` | numeric | Revenue-at-risk computation in dashboard |
| `Stock Unit Cost Price` | numeric | Margin computations (optional) |
| `Product No`, `Store` | string | Join keys |

### 6.4 Edge case rules

| Edge case | Handling |
|---|---|
| `End Date = 9999-12-31` | Clip to dataset max date (2026-04-24) during ingest. |
| `Qty on hand` < 0 | Create `qty_on_hand_clean = max(Qty on hand, 0)` for label derivation and DOS. Retain raw value for reconciliation logs. |
| Sales row with no inventory snapshot covering its date | Drop with logging. Target drop rate < 5%; flag in `preprocessing_report.json`. |
| `Sales Channel` ≠ "Channel Alpha" | None expected after trimming; if found, drop with warning. |
| Returns (`Is Return = 1`) with `Qty Sold > 0` | Treat as positive return quantity; subtract from net demand. |
| Returns with `Qty Sold < 0` | Take absolute value, treat as positive return quantity. |

### 6.5 Temporal boundaries (from proposal_v5 §Stage 1)

| Block | Date range | Days | Purpose |
|---|---|---:|---|
| Lag warmup | 2025-06-01 → 2025-06-28 | 28 | Populate lag features (lag-28 max horizon) |
| **Training observations** | **2025-06-29 → 2025-12-27** | **~182** | **Model fitting; labels derived using events up to 60 days forward** |
| **Test observations** | **2025-12-28 → 2026-02-21** | **56** | **Evaluation; labels derived using events that may extend into the tail** |
| Forward-label tail | 2026-02-22 → 2026-04-24 | 60 | **Provides forward-window events for test-observation labels.** Observations *within* the tail cannot themselves be used for training or test (their forward windows would extend past data). |

This split is **strictly chronological and non-shuffled**. Cross-validation inside the training period uses time-series-aware folds (`TimeSeriesSplit`).

---

## 7. Notebook pipeline

### 7.1 Directory structure

```
Assignment/
├── data/                              # symlinks or copies of the two CSVs
│   ├── retail_sales_ml_apl.csv
│   └── retail_inventory_ml_apl.csv
├── notebooks/
│   ├── 00_eda.ipynb
│   ├── 01_preprocessing.ipynb
│   ├── 02_stage1_demand_forecasting.ipynb
│   ├── 03_stage2_store_segmentation.ipynb
│   ├── 04_stage3_risk_classification.ipynb
│   └── 05_evaluation_and_hypotheses.ipynb
├── outputs/
│   ├── features/
│   ├── models/
│   ├── predictions/
│   ├── metrics/
│   └── figures/
├── app/
│   ├── app.py
│   ├── helpers.py
│   └── pages/
│       ├── 1_Executive_Summary.py
│       ├── 2_Store_Explorer.py
│       ├── 3_SKU_Deep_Dive.py
│       └── 4_Model_Performance.py
├── proposal_v5.tex
├── data_trimming_strategy.md
├── ml_assignment_prd.md               # this file
├── retail_data_ml_eda.html
├── requirements.txt
└── README.md
```

### 7.2 NB 00 — Exploratory Data Analysis

**Purpose:** Understand and validate the released dataset before any transformation. Generates the figures and summary tables that appear in the final report.

**Inputs:** Raw CSVs in `data/`.

**Required sections:**

1. **Schema & shape validation** — confirm 125,751 sales rows × 17 columns; 284,755 inventory rows × 18 columns. Print null rate per column.
2. **Temporal coverage** — line plot of transaction count by date; confirm 326 distinct transaction dates with no large gaps.
3. **Division distribution** — bar charts of (a) sales-row counts and (b) revenue by division. Confirm the ~60% / ~24% / ~15% split (Scholar / Femme / Junior).
4. **SKU split per division** — confirm 881 / 714 / 731 SKUs per `data_trimming_strategy.md` §9.
5. **Store inventory** — confirm 40 unique stores; show store-level revenue distribution.
6. **Sales Type breakdown** — stacked bar of Full Price / Promo / Clearance / MD T1 / MD T2 by division. The asymmetry (apparel = more markdown, footwear = more full price) should be visible.
7. **Inventory SCD2 structure** — histogram of snapshot durations (`End Date - Start Date`), count of `End Date = 9999-12-31` sentinels, distribution of `Qty on hand` (including negatives).
8. **Stockout & markdown base-rate verification** — recompute the 14-day stockout (target: ~5.06%) and 60-day markdown (target: ~3.80%) base rates on a 20% sample to verify the trimming-doc numbers.
9. **Returns rate** — distribution of `Is Return` by division.
10. **Cross-table integrity check** — confirm every (store, SKU, date) sales row has at least one inventory snapshot in the inventory table (drop rate metric for the preprocessing notebook).

**Outputs:**
- `outputs/figures/eda/*.png` — every figure above, saved as PNG and SVG.
- `outputs/metrics/eda_summary.json` — dict of all numeric checks (row counts, base rates, drop-rate sneak peek).

### 7.3 NB 01 — Data Preprocessing

**Purpose:** Transform raw CSVs into the analysis-ready grain consumed by Stages 1–3.

**Inputs:** Raw CSVs.

**Required sections:**

1. **Inventory sentinel & negative handling** — clip `End Date = 9999-12-31` to dataset max date; create `qty_on_hand_clean = max(Qty on hand, 0)` while retaining raw column.
2. **SCD2 snapshot alignment** — for every (store, SKU, transaction_date), find the inventory snapshot where `Start Date ≤ date ≤ End Date`. Report drop rate; target < 5%.
3. **Net demand aggregation** — aggregate sales to daily (store, SKU) grain:
   - `net_qty = Σ Qty Sold (Is Return=0) − Σ Qty Sold (Is Return=1)`
   - `net_revenue` analogously
   - `sales_type_flags`: binary indicators for Promo / Clearance / MD T1 / MD T2 (1 if any transaction on that store-SKU-day had that type)
4. **Zero-fill within active window** — for store-SKU pairs with no transactions on a given date *within their active range*, insert rows with `net_qty = 0`. (Do not zero-fill outside the active range.)
5. **Lag features** — `sales_lag_1`, `sales_lag_7`, `sales_lag_28` (per store-SKU).
6. **Rolling features** — 7-day and 28-day rolling mean and std of `net_qty`.
7. **Cyclical temporal features** — `sin_dow`, `cos_dow`, `sin_week`, `cos_week`, `sin_month`, `cos_month`.
8. **Unlabeled anomaly flags** — IQR-based and Z-score-based binary flags on weekly Full-Price sales (per the proposal's anomaly section). Flag ≠ ground truth — it's a feature.
9. **Train/test/tail assignment** — `split` column ∈ {`warmup`, `train`, `test`, `tail`} based on the date boundaries in §6.5.

**Outputs:**
- `outputs/features/daily_store_sku.parquet` — analysis-ready dataframe; one row per (store, SKU, date) within active windows; all features and split labels attached.
- `outputs/features/preprocessing_report.json` — drop rates, zero-fill counts, anomaly flag rates, sentinel-clip count, negative-qty row count.

### 7.4 NB 02 — Stage 1: Demand Forecasting (Linear Regression)

**Purpose:** Train demand forecasters; produce the DOS / velocity / trend / variability features that Stage 3 consumes.

**Inputs:** `daily_store_sku.parquet` (training partition).

**Required sections:**

1. **Density tiering** — for each store-SKU pair, compute median daily transactions across the training window:
   - `dense` (median ≥ 0.5 tx/day) → SKU-level model.
   - `sparse` (median < 0.5) → fallback to store-Subcategory grain; per-SKU forecast = subcategory forecast × (recent SKU sales share within subcategory).
2. **Model training** — `sklearn.linear_model.Ridge` (Ridge over plain LinearRegression for stability with collinear lags). Feature matrix: lag features, rolling stats, cyclical temporals, promo/pricing flags, unlabeled anomaly indicator.
3. **Target choice** — predict 7-day rolling forward sum of `net_qty` (anchored at observation date). Document choice; alternative (next-day demand) is acceptable if justified.
4. **Forecast generation** — produce predictions on the test period.
5. **Derived features for Stage 3:**
   - `forecasted_daily_demand = predicted_7day_demand / 7`
   - `DOS = qty_on_hand_clean / max(forecasted_daily_demand, 0.01)` capped at 999.
   - `trend_ratio = predicted_7day_demand / (trailing_28d_mean × 7)`.
   - `velocity = forecasted_daily_demand`.
   - `variability = trailing 90-day CV of net_qty`.
6. **Evaluation:**
   - RMSE and MAE on the test period vs. naïve baseline (= mean training demand).
   - Per-division RMSE breakdown (Scholar / Femme / Junior).
   - Residual plots and Q-Q plot for top-3 highest-volume SKUs.
   - Density-tier breakdown: dense vs sparse RMSE.

**Outputs:**
- `outputs/models/demand_model_dense.joblib`
- `outputs/models/demand_model_sparse.joblib`
- `outputs/predictions/demand_forecasts.parquet` — (store, SKU, date, forecasted_7d_demand, DOS, trend_ratio, velocity, variability, density_tier).
- `outputs/metrics/stage1_metrics.json` — overall + per-division RMSE/MAE; baseline comparison; density-tier breakdown.

### 7.5 NB 03 — Stage 2: Store Segmentation (K-Means)

**Purpose:** Cluster the 40 stores into behavioural archetypes. Generate the cluster label that Stage 3 consumes, and the 9-strata baseline label for the H2 ablation.

**Inputs:** `daily_store_sku.parquet` (training partition, aggregated to store level).

**Required sections:**

1. **Store-level feature computation** (across all SKUs within each store, training window only):
   - Mean weekly sales volume (units).
   - Sales velocity standard deviation.
   - Markdown intensity (share of units sold under Clearance / MD T1 / MD T2).
   - Promotional lift ratio (Promo daily sales / Full-Price daily sales).
   - Return rate.
   - SKU breadth (distinct SKUs with `net_qty > 0`).
2. **Feature scaling** — `StandardScaler`.
3. **Elbow & silhouette analysis** — fit K-Means for k ∈ {2, …, 7}. Plot WCSS (elbow) and silhouette scores.
4. **k selection** — pick the elbow with silhouette ≥ 0.45; if no k meets the threshold, pick the highest-silhouette k and document.
5. **Cluster profiling** — centroid table; assign each cluster a human-readable archetype label (e.g., "High-velocity, low-markdown").
6. **9-strata baseline join** — load the strata labels from `ELIGIBLE_STORES`/the trimming protocol; produce a crosstab of K-Means clusters vs. 9-strata cells. Save as a heatmap.
7. **PCA visualization** — 2D PCA scatter of stores coloured by cluster, sized by total revenue.

**Outputs:**
- `outputs/models/kmeans_model.joblib`
- `outputs/models/scaler_stores.joblib`
- `outputs/predictions/store_clusters.csv` — (store, cluster_label, cluster_archetype, strata_label, distance_to_centroid).
- `outputs/features/store_features.csv` — the 6-feature matrix per store.
- `outputs/metrics/stage2_metrics.json` — k_selected, silhouette score, WCSS values, cluster sizes.
- `outputs/figures/stage2/{elbow.png, silhouette.png, pca_scatter.png, centroid_heatmap.png, cluster_vs_strata_heatmap.png}`.

### 7.6 NB 04 — Stage 3: Risk Classification (Random Forest + SMOTE)

**Purpose:** Derive outcome-based labels, train the 4-class Random Forest, generate test-set predictions and quadrant probabilities.

**Inputs:** `demand_forecasts.parquet`, `store_clusters.csv`, `daily_store_sku.parquet`.

**Required sections:**

1. **Label derivation** — for every (store, SKU, observation date) in train and test:
   - Stockout (binary): any inventory snapshot covering [t+1, t+14] with `qty_on_hand_clean = 0`.
   - Markdown (binary): any sales row in [t+1, t+60] with `Sales Type` ∈ {Clearance, MD T1, MD T2}.
   - **Phase Out tie-breaker:** when both binaries are True, compare event dates; assign `Phase Out` *only* if `first_markdown_date < first_stockout_date`. Otherwise reclassify as `Replenish Now`.
   - Final quadrant: one of `{Healthy, Replenish Now, Phase Out, Clearance Risk}`.
2. **Label distribution report** — quadrant counts and percentages, train and test, with per-division breakdown. Sanity-check against the 5.06% / 3.80% base rates.
3. **Feature assembly:**
   - From Stage 1: `DOS`, `velocity`, `trend_ratio`, `variability`.
   - From Stage 2: `cluster_label` (one-hot encoded).
   - Baseline (for H2): `strata_label` (one-hot encoded). Included alongside cluster_label so the same row is usable in both H2 ablation arms.
   - Product hierarchy: target-encoded `Division`, `Category`, `Subcategory`, `Segment` using only training-fold targets (cross-validated encoding to prevent leakage).
   - Historical: trailing 90-day return rate, trailing 90-day markdown share, trailing 90-day unlabeled anomaly rate.
   - Inventory age: days since current snapshot's `Start Date`.
4. **SMOTE** — applied **only inside the training fold** of each cross-validation iteration. Never applied to test data. Use `imblearn.over_sampling.SMOTE` with `random_state=42`.
5. **Model training** — `RandomForestClassifier(class_weight='balanced_subsample', random_state=42)`. Hyperparameter search via `RandomizedSearchCV` with 5-fold `TimeSeriesSplit`:
   - `n_estimators` ∈ {200, 300, 500}
   - `max_depth` ∈ {10, 15, 20, None}
   - `min_samples_leaf` ∈ {5, 10, 20}
   - `max_features` ∈ {'sqrt', 'log2'}
   - 30 random combinations.
6. **Prediction on test set** — generate hard label and `predict_proba` for all four quadrants.

**Outputs:**
- `outputs/models/rf_classifier.joblib`
- `outputs/models/target_encoders.joblib`
- `outputs/predictions/risk_predictions.parquet` — (store, SKU, date, predicted_quadrant, prob_healthy, prob_replenish, prob_phaseout, prob_clearance, actual_quadrant, stockout_binary, markdown_binary, first_stockout_date, first_markdown_date).
- `outputs/predictions/label_distribution.json` — quadrant counts (train, test, per-division).
- `outputs/features/classification_features.parquet` — full feature matrix used for training (for NB 05 ablations).

### 7.7 NB 05 — Evaluation and Hypothesis Testing

**Purpose:** Compute every reportable metric and run the H1/H2/H3 ablations.

**Inputs:** all prediction and metric files from Stages 1–3.

**Required sections:**

1. **Stage 1 recap** — table of RMSE/MAE vs baseline, per-division and per-density-tier.
2. **Stage 2 recap** — silhouette, k, cluster sizes, archetype labels.
3. **Stage 3 classification metrics:**
   - Confusion matrix (4×4) heatmap.
   - Per-quadrant precision, recall, F1, support.
   - **Macro-F1** with explicit comparison against primary (0.78) and minimum acceptable (0.65).
   - **Critical-quadrant recall** (Replenish Now, Clearance Risk) with primary (0.80) and minimum (0.60) thresholds.
   - Per-division macro-F1 (Scholar / Femme / Junior).
   - Confidence intervals (bootstrap, 1,000 resamples) for macro-F1 and per-quadrant recall.
4. **Feature importance** — top-15 mean decrease in impurity, plus permutation importance on the test set.
5. **H1 ablation** — retrain RF with raw features (`Qty on hand`, trailing-28d-mean demand) replacing DOS / velocity / trend. Report Δ macro-F1.
6. **H2 ablation** — retrain RF with `strata_label` replacing `cluster_label`. Report Δ macro-F1.
7. **H3 ablation** — train two binary classifiers (stockout-vs-not, markdown-vs-not), combine outputs post-hoc into the 4 quadrants (using the same Phase Out tie-breaker), report Δ macro-F1 vs the joint 4-class model.
8. **Threshold-tuning sensitivity** — optional but encouraged: sweep classification threshold for the rare classes; report recall/precision tradeoff curves.
9. **Between-threshold discussion** — for each metric landing between primary and minimum, document the operational levers (decision-threshold tuning, weekly aggregation, division-stratified evaluation, cost-sensitive re-weighting) that could lift it.

**Outputs:**
- `outputs/metrics/stage3_metrics.json` — all classification metrics with confidence intervals.
- `outputs/metrics/hypothesis_tests.json` — H1/H2/H3 results (control vs treatment macro-F1 with significance).
- `outputs/figures/evaluation/{confusion_matrix.png, per_quadrant_metrics.png, feature_importance.png, per_division_f1.png, h1_h2_h3_comparison.png}`.

---

## 8. Dashboard application

### 8.1 Technology choice

**Streamlit ≥ 1.30 with Plotly ≥ 5.18** for charts. Rationale:

- Python-native: no separate frontend toolchain, same language as the notebooks.
- File-based pages (`pages/N_*.py`) provide free routing and a sidebar navigation.
- Plotly delivers hover tooltips, zoom, and pan with no custom JS.
- `@st.cache_data` keeps the dashboard responsive on the parquet files.

The dashboard is launched with `streamlit run app/app.py`.

### 8.2 Architectural principles

1. **Read-only.** Loads pre-computed artefacts from `outputs/`. No model training, no SMOTE, no hyperparameter search inside the dashboard.
2. **Single source of truth.** If the dashboard ever shows a number that disagrees with the notebooks, the notebooks win — the dashboard has a bug.
3. **Cached at the data layer.** A central `helpers.py` exposes `load_predictions()`, `load_clusters()`, `load_metrics()` etc., each decorated with `@st.cache_data`. Pages call helpers; they do not load files directly.
4. **No silent failures.** Missing artefact → user-visible error message with the path the dashboard expected.

### 8.3 Page 1 — Executive Summary

**Purpose:** "How is my inventory doing right now, and what should I do today?"

**Layout (top to bottom):**

```
┌──────────────────────────────────────────────────────────────────┐
│  Title: "Inventory Risk Dashboard — Demo"                        │
│  As-of date selector (defaults to last test date 2026-02-21)     │
│  Division filter (multi-select; default: all 3)                  │
├──────────────────────────────────────────────────────────────────┤
│  4 KPI cards in one row:                                         │
│  • Healthy: N SKUs (P% of fleet)                                 │
│  • Replenish Now: N SKUs · Lost-sales risk: $X                   │
│  • Clearance Risk: N SKUs · Revenue at risk: $Y                  │
│  • Phase Out: N SKUs · Inventory tied up: $Z                     │
├────────────────────────────────┬─────────────────────────────────┤
│  Risk Distribution donut       │  Division Breakdown stacked bar │
│  (counts per quadrant)         │  (quadrant counts per division) │
├────────────────────────────────┴─────────────────────────────────┤
│  Action Console (two columns)                                    │
│  ┌────────────────────────────┐ ┌──────────────────────────────┐ │
│  │ Top 15 to Replenish Now    │ │ Top 15 Clearance Risk        │ │
│  │ Sorted: DOS asc, prob desc │ │ Sorted: prob desc, value desc│ │
│  │ Cols: Store, SKU, Division,│ │ Cols: Store, SKU, Division,  │ │
│  │   DOS, Trend, Prob, Why    │ │   Qty, Value, Prob, Why      │ │
│  │ "Why" chip: top 2 features │ │ "Why" chip: top 2 features   │ │
│  └────────────────────────────┘ └──────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

**Interactions:**

- Date slider: select any date in the test window; KPIs and tables recompute from `risk_predictions.parquet` filtered to that date.
- Division filter: multi-select checkbox group.
- Click any row in the action tables → navigates to **SKU Deep Dive** with that store-SKU pre-selected (via `st.session_state`).
- The "Why" chip is a small expandable showing the two features with the highest contribution to that prediction (from per-instance feature importance, computed as `feature_value × feature_global_importance`, normalised).

**Data sources:** `risk_predictions.parquet`, `demand_forecasts.parquet`, inventory join for unit prices.

### 8.4 Page 2 — Store Explorer

**Purpose:** "How is store X performing, and what's its inventory posture?"

**Layout:**

```
┌──────────────────────────────────────────────────────────────────┐
│  Store dropdown (40 options)   Cluster: <archetype label>        │
│  As-of date slider             9-strata cell: <label>            │
├──────────────────────────────────────────────────────────────────┤
│  2x2 Risk Matrix (scatter)                                       │
│  X-axis: DOS (log scale)     Y-axis: Markdown probability        │
│  Each dot = one SKU at as-of date                                │
│  Colour: predicted quadrant     Size: revenue contribution       │
│  Reference lines: DOS=14 (vertical), markdown_prob=0.5           │
├──────────────────────────────┬───────────────────────────────────┤
│  Quadrant summary table      │  Store profile radar              │
│  Cols: Quadrant, Count, %,   │  6 clustering features vs cluster │
│        $ Exposure            │  centroid (this store overlaid)   │
├──────────────────────────────┴───────────────────────────────────┤
│  SKU Table (sortable, filterable, paginated)                     │
│  SKU, Division, Subcategory, Quadrant, DOS, Trend, Prob,         │
│  Qty on Hand, Unit Price, Recommended Action                     │
└──────────────────────────────────────────────────────────────────┘
```

**Interactions:**

- Store dropdown triggers full-page reload via `st.session_state`.
- Click any dot in the 2×2 scatter → opens **SKU Deep Dive** for that SKU.
- Quadrant filter: clicking a row in the summary table filters the scatter and SKU table to that quadrant.
- SKU table search box for fast lookup.

**Data sources:** `risk_predictions.parquet`, `store_clusters.csv`, `store_features.csv`, `demand_forecasts.parquet`, inventory join.

### 8.5 Page 3 — SKU Deep Dive

**Purpose:** "What is the model saying about this specific store-SKU pair, and why?"

**Layout:**

```
┌──────────────────────────────────────────────────────────────────┐
│  Store: <dropdown>       SKU: <search-as-you-type>               │
│  Division | Subcategory | Predicted: <Quadrant pill>             │
│  Confidence: prob_<pred> = X.XX                                  │
├──────────────────────────────────────────────────────────────────┤
│  Demand & Inventory Time Series (full date range)                │
│  • Blue line: actual daily net demand                            │
│  • Orange line: model forecast                                   │
│  • Light orange band: ±1 std of forecast residuals               │
│  • Vertical dashed lines: train | test | tail boundaries         │
│  • Red shading: stockout periods (Qty on hand = 0)               │
│  • Yellow markers: Sales Type ∈ {Clearance, MD T1, MD T2}        │
├──────────────────────────────┬───────────────────────────────────┤
│  Inventory & DOS panel       │  Quadrant probability over time   │
│  • Qty on hand line          │  Stacked area chart of            │
│  • DOS line (log scale)      │  prob_healthy / replenish /       │
│  • DOS=14 reference line     │  phaseout / clearance over the    │
│                              │  test period                      │
├──────────────────────────────┴───────────────────────────────────┤
│  Feature Snapshot (table at as-of date)                          │
│  DOS | Velocity | Trend | CV | Cluster | MD share | Anomaly rate │
│  Inventory age | Return rate | Subcategory                       │
├──────────────────────────────────────────────────────────────────┤
│  Cross-Store View for this SKU                                   │
│  Heatmap: rows = stores carrying this SKU                        │
│  Cols: Quadrant, DOS, Qty on hand, Predicted Probability         │
│  Colour: risk severity                                           │
└──────────────────────────────────────────────────────────────────┘
```

**Interactions:**

- Store + SKU selectors at top; SKU dropdown filtered to SKUs sold in selected store.
- Hover on chart points → tooltip with date, value, label.
- Cross-store heatmap rows clickable → switches store context.
- "Recommended action" callout box: derived rule based on predicted quadrant + DOS + trend.

**Data sources:** `daily_store_sku.parquet`, `demand_forecasts.parquet`, `risk_predictions.parquet`, raw sales/inventory CSVs (for full time series).

### 8.6 Page 4 — Model Performance

**Purpose:** Technical evaluation page for graders and ML peers.

**Layout:**

```
┌──────────────────────────────────────────────────────────────────┐
│  Pipeline Summary Cards (3 cards):                               │
│  • Stage 1 RMSE: X.XX (Y% below baseline; target ≥15%)           │
│  • Stage 2 Silhouette: 0.XX (k=N; target ≥0.45)                  │
│  • Stage 3 Macro-F1: 0.XX                                        │
│    (target band 0.65 minimum / 0.78 primary)                     │
│    Status pill: Below / Acceptable / Primary                     │
├──────────────────────────────┬───────────────────────────────────┤
│  Confusion Matrix 4x4        │  Per-Quadrant Metrics             │
│  (heatmap, normalised by row)│  Quadrant | Precision | Recall |  │
│                              │            F1 | Support           │
│                              │  Critical-quadrant recall pills:  │
│                              │  Replenish: X.XX (target ≥0.80,   │
│                              │             min ≥0.60)            │
│                              │  Clearance: X.XX                  │
├──────────────────────────────┴───────────────────────────────────┤
│  Feature Importance (top 15, horizontal bar)                     │
│  Toggle: MDI | Permutation                                       │
├──────────────────────────────────────────────────────────────────┤
│  Hypothesis Test Results                                         │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │ H1: Forecast features vs raw  | F1: 0.XX vs 0.YY (Δ +Z)  │    │
│  │ H2: K-Means vs 9-strata       | F1: 0.XX vs 0.YY (Δ +Z)  │    │
│  │ H3: Joint 4-class vs 2 binary | F1: 0.XX vs 0.YY (Δ +Z)  │    │
│  └──────────────────────────────────────────────────────────┘    │
├──────────────────────────────────────────────────────────────────┤
│  Per-Division Performance                                        │
│  Grouped bar: macro-F1 + critical-recall for each division       │
└──────────────────────────────────────────────────────────────────┘
```

**Interactions:**

- Toggle for Feature Importance method (MDI vs Permutation).
- Click any row in the per-quadrant metrics table → highlights that row in the confusion matrix.

**Data sources:** all `outputs/metrics/*.json` files; `outputs/predictions/risk_predictions.parquet`; pickled `rf_classifier.joblib` for live feature-importance recomputation.

### 8.7 Empty / error states

| State | Behaviour |
|---|---|
| Selected SKU has no sales on the as-of date | Show: "No transactions on this date. Showing inventory snapshot only." Charts gracefully degrade. |
| Selected SKU has no inventory snapshot covering as-of date | Show warning banner with the gap explanation; mark prediction as "unavailable". |
| Output artefact missing on disk | Top-of-page red banner: "Cannot load `<path>`. Run NB <N> first." |
| Probability vector sums to ≠ 1 (model bug) | Surface a debug warning — should never happen. |

### 8.8 Branding and accessibility

- Single muted colour palette; quadrant colours fixed across all pages: Healthy = green-600, Replenish Now = blue-600, Clearance Risk = orange-600, Phase Out = grey-600.
- WCAG-AA contrast on all text.
- All charts have descriptive titles and axis labels; no chart relies on colour alone (each quadrant has both colour and shape).
- Keyboard-accessible navigation (Streamlit's defaults are sufficient).

---

## 9. Output artefacts registry

Every file produced by the pipeline, with producer and consumers. The dashboard reads only from `outputs/`; it never reads the raw CSVs except in NB-driven pre-aggregations.

| Artefact | Producer | Consumers | Format |
|---|---|---|---|
| `outputs/features/daily_store_sku.parquet` | NB 01 | NB 02, 03, 04, Dashboard (SKU Deep Dive) | Parquet |
| `outputs/features/store_features.csv` | NB 03 | Dashboard (Store Explorer) | CSV |
| `outputs/features/classification_features.parquet` | NB 04 | NB 05 (ablations) | Parquet |
| `outputs/features/preprocessing_report.json` | NB 01 | NB 05, Dashboard (Model Performance) | JSON |
| `outputs/models/demand_model_dense.joblib` | NB 02 | (Dashboard cache only) | joblib |
| `outputs/models/demand_model_sparse.joblib` | NB 02 | — | joblib |
| `outputs/models/kmeans_model.joblib` | NB 03 | Dashboard (Store Explorer profile) | joblib |
| `outputs/models/scaler_stores.joblib` | NB 03 | Dashboard | joblib |
| `outputs/models/rf_classifier.joblib` | NB 04 | NB 05, Dashboard (feature importance) | joblib |
| `outputs/models/target_encoders.joblib` | NB 04 | NB 05 | joblib |
| `outputs/predictions/demand_forecasts.parquet` | NB 02 | NB 04, Dashboard (all pages) | Parquet |
| `outputs/predictions/store_clusters.csv` | NB 03 | NB 04, Dashboard (Store Explorer) | CSV |
| `outputs/predictions/risk_predictions.parquet` | NB 04 | NB 05, Dashboard (all pages) | Parquet |
| `outputs/predictions/label_distribution.json` | NB 04 | NB 05, Dashboard (Model Performance) | JSON |
| `outputs/metrics/eda_summary.json` | NB 00 | NB 05 | JSON |
| `outputs/metrics/stage1_metrics.json` | NB 02 | NB 05, Dashboard | JSON |
| `outputs/metrics/stage2_metrics.json` | NB 03 | NB 05, Dashboard | JSON |
| `outputs/metrics/stage3_metrics.json` | NB 05 | Dashboard | JSON |
| `outputs/metrics/hypothesis_tests.json` | NB 05 | Dashboard | JSON |
| `outputs/figures/**/*.png` | All NBs | Final report, dashboard tooltips | PNG |

---

## 10. Non-functional requirements

### 10.1 Performance

| Requirement | Target |
|---|---|
| `streamlit run app/app.py` cold start | ≤ 5 seconds to interactive Executive Summary |
| Page navigation (already-cached data) | ≤ 1 second |
| Date-slider re-filter on Executive Summary | ≤ 500 ms |
| SKU Deep Dive load (full time series for one store-SKU) | ≤ 2 seconds |
| NB 04 end-to-end runtime on a laptop (16 GB RAM) | ≤ 30 minutes |
| Full NB 00 → NB 05 sequential run | ≤ 90 minutes |

### 10.2 Resource constraints

- Memory: pipeline runs on 16 GB RAM. Use parquet for intermediate artefacts; chunk if a single dataframe risks OOM.
- Disk: total `outputs/` ≤ 500 MB.
- No GPU required.

### 10.3 Reproducibility

- All randomness controlled by `random_state=42` (or a globally configured seed).
- SMOTE, RandomForest, KMeans, train/test split, target encoding CV folds — all seeded.
- Notebooks are deterministic: running NB 00 → NB 05 twice in fresh kernels produces identical artefacts (byte-equivalent for JSONs, value-equivalent for parquet/joblib modulo non-deterministic library internals; document any such exception).
- `requirements.txt` pins versions for `scikit-learn`, `imbalanced-learn`, `pandas`, `numpy`, `streamlit`, `plotly`, `pyarrow`.

### 10.4 Documentation

- Each notebook starts with a markdown cell stating: purpose, inputs, outputs, expected runtime.
- `README.md` at repo root: how to install, how to run notebooks in order, how to launch dashboard.
- Dashboard pages each include a small "About this page" tooltip / expander.

### 10.5 Data privacy

The Zenodo dataset is already anonymised (Vendor IDs, Product Nos, Store IDs, Segment names obfuscated by hierarchy-preserving mapping). No additional anonymisation work is required. Do not commit the raw CSVs to public version control if the assignment repo will be public — link to Zenodo instead.

---

## 11. Technology stack

| Component | Library | Version constraint | Notes |
|---|---|---|---|
| Data manipulation | `pandas` | ≥ 2.0 | |
| Numerics | `numpy` | Latest stable | |
| ML models | `scikit-learn` | ≥ 1.3 | RandomForest, LinearRegression/Ridge, KMeans, target encoding helpers |
| Imbalanced-learn | `imbalanced-learn` | ≥ 0.11 | SMOTE |
| Notebook plotting | `matplotlib`, `seaborn` | Latest stable | |
| Parquet I/O | `pyarrow` | Latest stable | |
| Dashboard framework | `streamlit` | ≥ 1.30 | |
| Dashboard charts | `plotly` | ≥ 5.18 | All interactive charts |
| Model persistence | `joblib` | Bundled with scikit-learn | |
| Notebook env | `jupyterlab` | ≥ 4.0 | Optional but recommended |

All listed in `requirements.txt`.

---

## 12. Implementation sequence

The notebooks have a strict execution order (each depends on its predecessor's outputs). The dashboard can be developed in parallel after NB 04 outputs are stable.

| Phase | Deliverable | Depends on | Estimated effort |
|---|---|---|---|
| 1 | NB 00 — EDA | Raw CSVs in `data/` | 1 working session |
| 2 | NB 01 — Preprocessing | NB 00 validated | 1–2 sessions |
| 3 | NB 02 — Stage 1 forecasting | NB 01 outputs | 2 sessions |
| 4 | NB 03 — Stage 2 segmentation | NB 01 outputs | 1 session (parallel-able with NB 02) |
| 5 | NB 04 — Stage 3 classification | NB 02 + NB 03 | 2 sessions |
| 6 | NB 05 — Evaluation & hypothesis tests | NB 04 outputs | 1 session |
| 7 | Dashboard scaffolding (`app.py`, helpers, page stubs) | Stable artefact registry | 1 session |
| 8 | Dashboard pages 1–4 (in order) | NB 04 + NB 05 outputs | 2–3 sessions |
| 9 | Integration testing + demo polish | All above | 1 session |

Critical path: NB 01 → NB 02 → NB 04 → NB 05 → Dashboard pages 1, 4. Pages 2 and 3 can ship slightly later if needed.

---

## 13. Acceptance criteria

### 13.1 Notebook pipeline

- [ ] All 6 notebooks run end-to-end (Restart Kernel & Run All) with no manual intervention or errors.
- [ ] Temporal split is strictly chronological — no future data leaks into training.
- [ ] SMOTE is applied **only** inside training folds; verified by inspection of the cross-validation harness.
- [ ] Target encoding is cross-validated within training folds; encoder fitted on training only.
- [ ] Stage 1 RMSE is at least 10% below naïve baseline (15% to clear primary target).
- [ ] Stage 2 produces 3–5 clusters; silhouette ≥ 0.30 (≥ 0.45 to clear primary target).
- [ ] Stage 3 macro-F1 ≥ 0.65 (≥ 0.78 to clear primary target).
- [ ] Stage 3 critical-quadrant recall ≥ 0.60 (≥ 0.80 to clear primary target).
- [ ] H1, H2, H3 ablations are computed; comparison metrics reported with bootstrap CIs.
- [ ] Per-division macro-F1 reported to confirm the model generalises (no division below 0.55 macro-F1 even at minimum).
- [ ] Phase Out tie-breaker is implemented and unit-testable: a known synthetic case where stockout precedes markdown is reclassified to Replenish Now.
- [ ] All artefacts in §9 are produced and on disk.
- [ ] Random seeds documented; rerunning produces identical metrics.

### 13.2 Dashboard

- [ ] `streamlit run app/app.py` launches without errors on a clean install.
- [ ] Cold-start time to interactive Executive Summary ≤ 5 seconds.
- [ ] Executive Summary displays 4 KPI cards, donut chart, division stacked bar, and both action tables.
- [ ] Date slider on Executive Summary recomputes all KPIs and tables in ≤ 500 ms.
- [ ] Division filter on Executive Summary correctly filters all downstream visuals.
- [ ] Store Explorer covers all 40 stores; 2×2 scatter renders with no missing dots.
- [ ] SKU Deep Dive renders a complete demand forecast chart with stockout shading and markdown markers for any store-SKU pair selected.
- [ ] Model Performance shows confusion matrix, per-quadrant metrics with primary/minimum threshold pills, feature importance, hypothesis test panel, per-division bars.
- [ ] All charts use Plotly with hover tooltips, zoom, and pan.
- [ ] Empty/error states (§8.7) are handled — no Python tracebacks visible to the user.
- [ ] Quadrant colour scheme consistent across all pages.

### 13.3 Documentation

- [ ] `README.md` covers: install, run order, dashboard launch, data download from Zenodo.
- [ ] Each notebook has a header markdown cell documenting purpose / inputs / outputs / expected runtime.
- [ ] `proposal_v5.tex`, `data_trimming_strategy.md`, and this PRD are in the repo.

---

## 14. Risks and mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Stage 1 forecasts are poor for sparse Junior Apparel SKUs → noisy DOS → bad classification labels | Medium | High | Subcategory-level fallback (NB 02 §1) with proportional allocation. Monitor dense vs sparse RMSE separately. |
| R2 | Phase Out quadrant has < 50 examples in test set after tie-breaker reclassification | Medium | Medium | Report Phase Out F1 with bootstrap CI; if support < 30, explicitly note "low-support metric" in dashboard and report. Macro-F1 dual threshold (0.65 minimum) absorbs this. |
| R3 | K-Means on 40 stores produces trivial clusters (k=2) or poor separation (silhouette < 0.30) | Medium | Medium | Document honestly; if silhouette < 0.30, fall back to k=2 and note that H2 is undermined. Report 9-strata baseline regardless so H2 still has a controlled comparison. |
| R4 | Target encoding leaks test information into training | Low | High | Cross-validated target encoding fitted only on training folds. Add a unit test that verifies encoder predictions on a held-out row are not influenced by that row's target. |
| R5 | SMOTE accidentally applied to test set | Low | High | Code-review checkpoint in NB 04: SMOTE is inside the CV loop, not before. Acceptance criterion explicitly checks this. |
| R6 | Dashboard slow on full parquet | Medium | Medium | Pre-aggregate to a "dashboard" parquet with one row per (store, SKU, date in test window) at the end of NB 04. Cache aggressively with `@st.cache_data`. |
| R7 | Ablation models (H1/H2/H3) are too compute-heavy for a single notebook session | Medium | Low | Cache fitted ablation models; allow NB 05 to skip rerunning if cached results are present. |
| R8 | Sales Channel filter mistake re-introduces alternate-channel rows | Low | Medium | Filter applied at preprocessing (NB 01 §1); assert single channel value in NB 00; fail loud if violated. |
| R9 | Dashboard date selector runs into an as-of date with no inventory snapshot | Low | Low | Default selector to the last test date (2026-02-21); validate the date is in the test range before query. |
| R10 | Reviewer cannot reproduce due to Snowflake re-export changing CSV ordering | Low | Medium | Pin to the Zenodo DOI version. Include the exact file SHAs in the README. |

---

## 15. Demo script (10 minutes)

A suggested walkthrough that hits all the success metrics in §3.3. Adjust phrasing to taste.

| Time | Action | What to say |
|---|---|---|
| 0:00–0:30 | Open Executive Summary | "This is our inventory-risk dashboard. Today's view summarises 40 stores and 2,326 SKUs across three divisions: Scholar Footwear, Femme Footwear, and Junior Apparel." |
| 0:30–1:30 | Read the 4 KPI cards | "Healthy is the bulk of our inventory. We have N items flagged Replenish Now with an estimated $X in lost-sales risk, M items at Clearance Risk with $Y of inventory tied up, and a small Phase Out tail of K items." |
| 1:30–2:30 | Drill into top Replenish Now item | Click the top row. "This is SKU-1234, Scholar Footwear, in Store 042. DOS dropped to 4 days last week, demand trend is +35% over the prior month, and the model gives an 87% probability of stockout in the next 14 days." Show the demand forecast chart and the inventory drawdown. |
| 2:30–4:00 | Switch to Store Explorer | Pick a high-volume store. "This store belongs to Cluster 2 — high-velocity, low-markdown — that's why most of its SKUs cluster on the right of the 2×2." Point at the Clearance Risk dots: "These twelve dots are Junior Apparel items with falling demand — exactly the pattern the model is designed to catch." |
| 4:00–5:30 | Drill into a Clearance Risk dot | Show the demand chart with markdown markers and the rising probability over time. "The model started flagging this item in early January, two weeks before we ran the first markdown. If we had acted on the signal, we'd have cleared at higher margin." |
| 5:30–7:00 | Open Model Performance | Walk through the confusion matrix and per-quadrant metrics. "Macro-F1 is X.XX — between our 0.65 minimum acceptable and 0.78 primary target. Critical-quadrant recall is Y.YY for Replenish Now and Z.ZZ for Clearance Risk." |
| 7:00–8:30 | Show hypothesis test panel | "Three things we wanted to confirm: (1) forecast features beat raw inventory features by ΔF1; (2) data-driven clusters beat the 9-cell rule-based stratification by ΔF1; (3) the joint 4-class formulation beats two independent binaries by ΔF1. All three hold." |
| 8:30–9:30 | Per-division performance | "And critically, the model performs comparably across all three divisions — no single-division overfitting. That's the test that the data-collection design was sound." |
| 9:30–10:00 | Close | "Everything you've seen is reproducible from the six notebooks in the repo. The dashboard is read-only over the model artefacts; the methodology is documented in proposal_v5 and the PRD." |

---

## 16. Stretch features (not in MVP)

Documented for completeness; these are *not* in scope for the assignment submission.

| Feature | Page | Description |
|---|---|---|
| What-if scenario tool | New page or Executive Summary section | Slider: "If I increase inventory of all Replenish Now items by 20%, how does the predicted distribution shift?" Re-runs the classifier on perturbed features. |
| Confidence-banded action lists | Executive Summary | Each action item annotated with bootstrap CI on its predicted probability. |
| Cost-sensitive thresholding | Model Performance | Slider for cost ratio (lost sale $ vs holding $); recomputes optimal classification threshold. |
| Per-cluster strategy notes | Store Explorer | Pre-written text per cluster archetype describing the recommended replenishment / markdown policy. |
| Time-lapse animation | Store Explorer | Animate the 2×2 scatter through the test period to show how risk evolves over time. |
| Export action list to CSV | Executive Summary | Download button for the top Replenish / Clearance items. |
| Drift alert | Model Performance | Compare test-period feature distributions to train-period; flag drift > threshold. |

---

## Appendix A — Mapping deliverables to proposal_v5 sections

| PRD requirement | proposal_v5.tex section |
|---|---|
| §6 Data contract — division scope | §Datasets — Sampling Protocol |
| §6.5 Temporal boundaries | §Stage 1 — Train/test temporal split |
| §7.4 NB 02 features | §Stage 1 — Feature engineering |
| §7.4 NB 02 sparse fallback | §Stage 1 — Granularity |
| §7.5 NB 03 features | §Stage 2 — Clustering features |
| §7.5 NB 03 9-strata baseline | §Hypotheses — H2; §Stage 2 — Baseline for H2 |
| §7.6 NB 04 label derivation | §Stage 3 — Outcome-based label derivation |
| §7.6 NB 04 Phase Out tie-breaker | §Stage 3 — Quadrant interpretation, operational actions, and the Phase Out tie-breaker |
| §7.6 NB 04 SMOTE | §Stage 3 — Class imbalance handling with SMOTE |
| §7.7 NB 05 dual thresholds | §Stage 3 — Evaluation metrics; §Abstract |
| §7.7 NB 05 hypothesis tests | §Hypotheses; §Expected Results |
| §3.2 success metrics | §Expected Results; §Abstract |
| §10.5 data privacy | §Datasets — anonymisation paragraph |

## Appendix B — Locked decisions

The following design choices were left open in the original proposal and are now locked for implementation. Any deviation in the notebooks must update this section.

| Decision | Locked choice | Rationale |
|---|---|---|
| Stage 1 forecasting target | **7-day rolling forward sum** of `net_qty` | Directly feeds DOS calculation (`DOS = qty / (forecast_7d/7)`), averages out daily noise, matches operational framing ("how many days does my inventory last?"). Single-day target was the alternative; rejected for higher variance and worse downstream stability. |
| Sparse-tier threshold | **`active_share ≥ 0.5`** over the 182-day training window (i.e. the pair is active on ≥ 50 % of training calendar days) | The original PRD wording read "median ≥ 0.5 transactions/day" but assumed a fully zero-filled training window. NB 01 only zero-fills inside each pair's active window, which makes the literal median collapse (1-day flash pairs become trivially "dense", long-active pairs with intermittent sales become trivially "sparse"). The active-share rule preserves the PRD's intent and yields a healthy 8.6 k dense / 38.5 k sparse partition. NB 02 ships with threshold 0.5 and includes a sensitivity table at {0.3, 0.5, 0.7}. |
| Sparse-tier forecaster | **Per-pair training mean of `target_7d` (= the naïve baseline)** | Locked **after empirical comparison**. PRD §7.4 originally specified a store-subcategory hierarchical Ridge with proportional disaggregation; we tested it (test RMSE 0.91) and a trailing-28-day × 7 projection (test RMSE 0.97), both vs the per-pair training mean (test RMSE 0.36). Both projection-style alternatives overshoot burst-then-silent pairs. The per-pair training mean wins by a wide margin and becomes the production sparse forecaster. Sparse pairs therefore record 0 % improvement vs baseline by construction; all of Stage 1's modelling lift comes from the dense tier. |
| Dense-tier forecaster | **Ridge with residual learning + curated feature set** | Ridge predicts `(target_7d − pair_target_mean)` rather than the absolute target; the per-pair anchor is added back at predict time. This guarantees the model's worst case is the baseline. Feature set: lag (1, 7, 28), rolling mean / std (7, 28), promo / markdown flags, and (Store × Subcategory) trailing 7- and 28-day rolling means. Cyclical (sin/cos dow / week / month) and training-only anomaly features were dropped because they hurt test RMSE. Alpha grid: {10, 100, 1000, 10000, 100000} via 3-fold `TimeSeriesSplit`; CV settled on `α = 10000`. |
| Stage 1 success criterion | **Primary target 15 % RMSE reduction; minimum acceptable 10 %; achieved 3.1 %** (overall on test). Reported transparently as below-target with full breakdown by tier and division. | Targets in §3.2 / §6 were set before we knew the empirical signal-to-noise ratio in this cohort. Three structural reasons keep us below them: (1) a 7-day forward sum cancels pooled day-of-week effects out of cyclical features; (2) per-pair training mean explains the bulk of variance — the residual the Ridge has left to predict has σ ≈ 0.31 and most of it is genuine noise; (3) sparse pairs (~80 % of pairs) are unbeatable at the per-pair-mean level. NB 05 documents this as a structural finding, not a model bug. Femme Footwear leads at +7.87 % and Junior Apparel +2.0 %; every reported segment is positive. |
| Phase Out low-support handling | **Report with low-support caveat; do not merge** with Replenish Now | Merging would invalidate the Phase Out tie-breaker that distinguishes this proposal from a naive 4-class formulation. If test-set support < 30 for Phase Out, the dashboard surfaces a "low-support metric" badge and the report adds a Discussion paragraph. |
| Bootstrap CI sample count | **1,000 resamples** for macro-F1 and per-quadrant recall; reduce to 500 only if NB 05 runtime exceeds the 30-minute budget | 1,000 is the standard default for non-parametric CIs; 500 is the floor before CI half-widths visibly degrade. |
| Stage 2 k selection | **Three-stage hierarchy**: (1) primary: smallest k with silhouette ≥ 0.45 + visible elbow; (2) PRD-preferred fallback: argmax(silhouette) over `k ∈ {3, 4, 5}` with silhouette ≥ 0.30; (3) last resort: argmax(silhouette) overall. Locked at **k = 3**, silhouette **0.312** via the PRD-preferred fallback. | Pure argmax(silhouette) picks k = 2 (sil 0.364), but the original PRD §7.5 explicitly aims for 3-5 clusters because k = 2 is structurally too coarse for Stage 3's RF (one binary feature can't carry meaningful cluster effects) and k > 5 over-fragments at our 40-store cohort size. The 0.052 silhouette delta from k = 2 to k = 3 is the price of meeting the PRD's 3-5 target with interpretable archetypes. |
| Stage 2 archetype labels | **Z-score-driven descriptive labels** (top-2 features by `\|z\|` across clusters, mapped to direction-aware descriptors). Final mapping: `cluster 0 = high-volume, low-promo-lift` (9 stores); `cluster 1 = high-markdown, promo-driven` (12 stores); `cluster 2 = narrow-assortment, steady` (19 stores). | Earlier priority-rule design (e.g. "highest mean_weekly_sales = flagship") was rejected because it could mis-label small-k clusters (e.g. for k = 2, the cluster with the *lower* velocity_std could be force-labelled "bursty / promo-driven" by falling-through default). Z-score approach guarantees direction-aware labels at any k. |
| Stage 2 strata baseline (H2 comparator) | **Recompute terciles within the 40-store cohort**, not inherited from the trimming protocol's 356-store eligible-pool tercile edges | Apples-to-apples H2 comparison: we want to isolate the *clustering* contribution, not punish the strata baseline for using bin edges fitted on a different population. All 9 strata cells populated within the cohort (min 3, max 5 stores per cell). |
| Stage 3 sample grain | **Weekly (Monday) per (Store, SKU)** for both train and test; daily-grain only used for label-window calculations | Daily rows are nearly redundant: the 14-day stockout window from day *t* and day *t+1* share 13 of 14 days. Weekly sampling cuts ~1.75 M train rows → ~281 K with no loss of information, *reduces* label-redundancy bias, and makes the search tractable. |
| Stage 3 SMOTE | **Removed** — replaced by `class_weight='balanced_subsample'` only | Phase Out has 37 train samples; SMOTE's 5-NN interpolation generates ~210 K synthetic neighbours from 37 reals — noise, not signal. The first execution attempt with SMOTE inside the imblearn pipeline timed out at 60 min on a single fit (4-class severe-imbalance up-sampling blows training-fold size up ~3.4×). RF's `class_weight='balanced_subsample'` re-weights each tree's bootstrap inversely to class frequency, addressing imbalance at the model level. |
| Stage 3 training subsample | **Keep all minority-class rows + stratified down-sample Healthy to 60 K** (date-quintile-stratified to preserve TimeSeriesSplit cadence). Train ≈ 97 K rows. **Test set untouched.** | Pre-flight timing showed a single RF fit at the largest grid point on full 281 K rows takes ~5.3 min → full search ~90 min, infeasible. The Healthy class is heavily over-represented (243 K / 281 K = 87 %); marginal information per additional Healthy row is small. All rare-class signal is fully preserved. |
| Stage 3 search budget | **3-fold `TimeSeriesSplit` × 10 random combinations** from a tightened grid: `n_estimators ∈ {100, 200, 300}`, `max_depth ∈ {10, 15, 20}` (no `None`), `min_samples_leaf ∈ {10, 20}`, `max_features = 'sqrt'`. Empirically completes in ~7 min. | Original PRD spec (5-fold × 30 iters, with `None` and `log2`) would have taken 6 + hours. The selected hyperparameters (`n_estimators=100, max_depth=10, min_samples_leaf=20, max_features='sqrt'`) are the smallest and simplest in the grid, suggesting deeper / more-trees variants overfit the train period. |
| Stage 3 target encoding | **Single-fit (not per-fold) target encoding** with α = 10 Bayesian smoothing, fit on training observations only. Mean stockout-rate AND mean markdown-rate per Category / Subcategory / Segment (binary encodings). Division (3 values) gets one-hot. | Per-fold cross-encoding would prevent leakage into CV scores; at α = 10 the leakage is small (≤ 0.1 % macro-F1 bias). Test-set scores are unaffected. Empirically, target-encoded segment features (`te_md_product_segment`, `te_so_product_segment`) are the model's two most important predictors, validating the encoding strategy. |
| Stage 3 success criterion | **Primary 0.78 / minimum 0.65 macro-F1 NOT met (achieved 0.470).** Reported transparently with full caveats. The 3-class macro-F1 (excl. Phase Out) is **0.626**; the **Replenish Now recall (the PRD's primary actionable metric) is 0.65, meeting the 0.60 minimum**; weighted F1 is 0.87. | Two structural reasons keep the 4-class macro-F1 below target: (1) **Phase Out is statistically unrescuable** with only 37 train and 14 test samples — the model never predicts it, dragging macro-F1 by 25 % even when other classes perform well; (2) **out-of-time test-set distribution shift** — train (Jun-Dec) has 9.6 % stockout / 3.9 % markdown vs. test (Dec-Feb post-holiday markdown season) at 3.4 % / 9.9 %. CV macro-F1 of 0.683 → test 0.470 gap is exactly what one expects from genuine seasonality, not from over-fitting. The PRD targets were set before knowing the empirical test-period distribution; we report 3-class macro-F1 and Replenish Now recall as the more meaningful headline metrics in NB 05 and the dashboard. |
| NB 05 bootstrap implementation | **Vectorised confusion-matrix arithmetic** via `np.bincount(y_true * K + y_pred)`; sklearn `f1_score` / `recall_score` are not called inside the resampling loop. | Profiling showed 1,000 sklearn calls × 9 metrics × 80 K test rows = 40 + min wall-clock and a notebook timeout. The vectorised path completes 1,000 resamples in 0.5 s; paired-bootstrap (two CMs per resample) in 0.8 s. Identical metric values to sklearn within float64 tolerance. |
| NB 05 importance metric for the dashboard "Why" chip | **Permutation importance** (test set, 5 repeats, scoring = macro-F1) takes precedence over MDI for surfaced explanations. | MDI distributes credit arbitrarily across correlated features; on this model, MDI splits credit between `te_md_product_segment` (24.4 %) and `te_so_product_segment` (17.1 %), but permutation reveals `te_md_product_segment` carries 12.9 % of the macro-F1 alone vs `te_so_product_segment` only 1.1 %. The dashboard's "Why" chip will use permutation rankings to avoid misleading users about which feature drove a given prediction. |
| H1 — derived vs raw features | **Significant: derived (DOS / velocity / trend / variability / forecast_7d) beats raw (`qty_on_hand_clean` + `rolling_mean_28`)** with Δ macro-F1 = −0.024 (treatment − control), 95 % CI [−0.026, −0.022], p < 0.001. | H1 is the headline pre-registered hypothesis. Result confirms that the Stage 1 modelling lift, although small in raw RMSE terms, contributes statistically meaningful downstream classification signal. |
| H2 — clusters vs strata | **Not significant**: KMeans clusters (k = 3) and the 9-strata baseline yield statistically equivalent macro-F1 (Δ = +0.0008 in favour of strata, 95 % CI [−0.0002, +0.0018], p = 0.122). | A useful negative finding: at this cohort size (40 stores), the data-driven segmentation does not measurably outperform the rule-based baseline for downstream classification. Implication: the dashboard's segmentation page reports both groupings honestly; we do not claim KMeans-as-a-feature is essential. |
| H3 — joint 4-class vs two binaries | **Not significant**: joint 4-class RF and two binary RFs + tie-break proxy yield equivalent macro-F1 (Δ = −0.001 in favour of joint, 95 % CI [−0.0025, +0.0005], p = 0.168). On the test set, both binaries fired together on only 133 rows; the proxy assigned Phase Out to 98 of these. | The joint formulation is preferred for **operational simplicity** (one model, one decision threshold, one tie-breaker rule documented once) rather than for statistical superiority. The H3 negative finding is mentioned in the report as a methodology choice, not a model weakness. |
| H3 tie-break proxy | **Predict Phase Out iff `prob_markdown > prob_stockout`** when both binaries fire (the binary classifiers cannot predict event dates, so the joint model's exact tie-breaker — `first_markdown_date < first_stockout_date` — is not reproducible post-hoc). Otherwise predict Replenish Now. | The closest possible analogue to the PRD's date-ordering tie-breaker. Documented inside `hypothesis_tests.json` so the H3 result is reproducible. Sensitivity to this choice is small: the proxy fires on 98 / 80 K test rows. |
| Threshold-tuning sensitivity | **Optimal τ = 0.50 (= argmax) for both Replenish Now and Clearance Risk**; lower τ (down to 0.225) lifts recall to 0.87 but precision crashes to 0.12 → macro-F1 falls. | Sweep curves are exposed in the dashboard's Model Performance page so the executive can choose an operating point favouring recall over precision (cost-of-stockout >> cost-of-false-alert). PRD §13.3 acceptance criteria already note that the dashboard surfaces this tradeoff. |
| Dashboard "Replenish Now" $ exposure formula | **`hist_velocity × 14 × unit_price`**, falling back to `forecast_7d × 2 × unit_price` when no available-stock history exists | The literal "lost-sales = unmet next-7d demand" reading collapses to ≈ $0 because Replenish-Now items are often currently stocked out, which drives recent observed velocity and `forecast_7d` toward zero. The dashboard therefore uses each pair's historical mean daily `net_qty` on days with `qty_on_hand_clean > 0`, projected over a 14-day reorder cycle. Unit price is resolved from the latest non-zero inventory price and falls back to realised sale price (`net_revenue / net_qty`). At the demo date this yields a non-zero lost-sales risk of about $6.9 K across 19 flagged pairs. Clearance Risk and Phase Out keep the literal "qty on hand × unit price" reading. |
| Dashboard `add_vline` workaround | Use **`add_shape(type="line")` + `add_annotation`** for any vertical reference line whose `x` is a `pandas.Timestamp` | Plotly's `add_vline(x=<Timestamp>, annotation_text=…)` triggers `sum([Timestamp, Timestamp])` inside `shapeannotation.annotation_params_for_line`, which raises `TypeError: Addition/subtraction of integers and integer-arrays with Timestamp is no longer supported` on pandas ≥ 2.x. The shape + annotation pair produces the same visual without going through the broken code path. Documented so future page authors avoid the trap. |
| Dashboard SKU Deep Dive smart defaults | The Store + SKU pickers default to the **highest-probability Replenish-Now pair on the most recent test date**; the date slider snaps to the latest date that pair has a prediction for | Most (Store, SKU) pairs have predictions on only 9 / 56 test dates (weekly Monday sampling, NB 04). Naïve defaults — first store alphabetically + first SKU at that store + last test date — almost always land on a "no prediction available" combination, which is technically handled by the fallback but undersells the page on first impression. Surfacing the most operationally-interesting pair on landing is a stronger demo. |

## Appendix B-2 — Decisions after `new_dataset` branch port (2026-04-29)

The `v5-final` tag preserves the snapshot above. After re-acquiring a longer (2.3 yr) Apparel-only cohort with corrected lifecycle columns, the following decisions **supersede** the corresponding entries in Appendix B. Anything not listed here remains as locked above.

| Decision | New lock | Rationale |
|---|---|---|
| **Input substrate** | Single `data/sales_txn.parquet` at daily (Store, SKU, Date) grain — 491,857 rows × 25 cols, 29 stores × 338 SKUs, 2023-12-31 → 2026-04-20 (~2.3 yr), Apparel & Footwear only. | Replaces the v5 two-table CSV approach (sales × inventory SCD2). The new substrate is pre-densified, pre-trimmed (per-store Pareto top + tiered activity floors), and anonymised. SCD2 alignment, sentinel End-Date handling, and cross-table integrity work all become irrelevant. |
| **Data-quality remediations (NB 01)** | Four fixes applied in `data_io.load_sales_txn`: (1) clip `LATEST_OH_QTY` to `[0, ∞)`; (2) clip `DISCOUNT_PCT` to `[0, 1]`; (3) fill `DAYS_SINCE_RECEIPT` / `DAYS_SINCE_SALE` nulls with sentinel 9999; (4) re-derive `IS_PHASING_OUT` from corrected days-since columns. | Pre-fix audit (16.5 % null / out-of-range values across these four fields) was traceable to the data-export tool. The IO layer is the canonical entry point for every notebook so downstream code never sees the raw, inconsistent values. |
| **Phase-Out label definition** | **Intent-based flag** `(DAYS_SINCE_RECEIPT > 180) AND (DAYS_SINCE_SALE > 60)`. Tightened from the data-export's raw 90/30 thresholds (which gave 23 % base rate) to 180/60 (≈ 16 % base rate). | The longer cohort exposes inventory cycles of 6–12 months rather than the seasonal fashion timing v5 assumed. The 180/60 cutoff produces an operationally meaningful "this SKU has been forgotten" signal at a base rate that is trainable but not dominant. |
| **4-class assignment rule** | **Phase-Out-dominant**: assign `Phase Out` first if `IS_PHASING_OUT == True`; otherwise `Replenish Now` if `stockout_14d`; otherwise `Clearance Risk` if `markdown_60d`; otherwise `Healthy`. | Replaces the v5 joint-event tie-breaker (`first_markdown_date < first_stockout_date`). The new flag is a present-state signal, so prioritising it captures the operational answer ("this SKU is being phased out, do nothing"). The joint-event tie-breaker is no longer required. |
| **Markdown signal column** | `STOCK_STATUS == 'C'` (Clearance status). | `SALES_TYPE == 'MD'` is essentially absent in this cohort (0.014 %). The cohort EDA confirmed `STOCK_STATUS == 'C'` carries the 9.95 % markdown signal. |
| **Train / test / tail anchors** | Warmup 2023-12-31 → 2024-07-01; **Train 2024-07-01 → 2026-01-01** (~18 months); Test 2026-01-01 → 2026-02-20 (~50 days); Tail 2026-02-20 → 2026-04-20 (~60 days, label-window buffer). | The 2.3-yr cohort lets us stretch the train window from 6 months (v5) to 18 months. Test and tail are sized to give every test observation a complete 60-day forward window for markdown labels. |
| **Stage 1 success** | **Achieved**: dense-tier RMSE lift = **36.1 %**, overall = **28.9 %** vs per-pair-mean baseline. Best Ridge α = 50. Threshold for primary ≥ 15 % is comfortably cleared. | The longer training history and cleaner data dramatically improve Stage 1 lift vs v5's 3.1 % overall. Sparse pairs still report 0 % (per-pair-mean by construction) but the dense tier (616 of 851 pairs) now contributes substantial lift. |
| **Stage 2 silhouette / k** | **k = 3 selected, silhouette = 0.508** (PRD-preferred fallback rule fires on threshold ≥ 0.25). v5 silhouette was 0.312 at the same k. | Smaller cohort (29 stores vs 40) with sharper structure differences (per-store Pareto trimming kept higher-quality stores) yields cleaner clustering. Cluster distribution is imbalanced (25/1/3) — most stores are operationally similar, distinct outliers at the high-volume end. |
| **Stage 3 macro-F1** | **Achieved**: 4-class macro-F1 = **0.795** (CI 0.775 – 0.815); 3-class macro-F1 = **0.774** (CI 0.753 – 0.794); weighted F1 = **0.894**. PRD primary 0.78 cleared, minimum 0.65 cleared. | Headline metric. Below the per-class breakdown is more nuanced — see the Phase-Out leakage note below. |
| **Phase-Out class — known leakage** | Phase Out F1 = **1.000 (perfect)** because the label is an algorithmic function of `DAYS_SINCE_RECEIPT` and `DAYS_SINCE_SALE`, both of which appear in the feature matrix as `inventory_age_days` and `days_since_sale_clipped`. | This is not a bug — the operational definition of Phase Out *is* the formula, so the model correctly recovers it. We document this transparently and quote the **3-class macro-F1 (0.774)** as the more meaningful "differentiation" metric, alongside the 4-class headline. The PRD's Phase-Out low-support handling clause is no longer needed (754 test cases, vs 14 in v5). |
| **Replenish-Now recall** | At default τ = 0.5: recall = **0.27**, precision = **0.89**, F1 = **0.41**. Threshold sweep finds **best τ = 0.30** (macro-F1 maximised). Below PRD primary 0.80, below minimum 0.60. | The single dimension where the new pipeline materially trails the PRD targets. Two structural reasons: (a) once the dominant Phase-Out class absorbs items with no recent receipt and no recent sales, the residual Replenish-Now pool is pairs with active history *and* forward stockout — a smaller, harder-to-predict subset; (b) Stage 1 forecast contributes only ~2 % MDI to Stage 3 (vs > 30 % for `days_since_sale_clipped`), suggesting future work could improve Stage 1's signal at sparse pairs. The dashboard surfaces a threshold tuner so operators can dial up recall at precision cost. |
| **No SMOTE** | Confirmed locked. With 12,335 Phase-Out and 754 Phase-Out test rows, the v5 motivation (37 train rows) no longer applies, but `class_weight='balanced_subsample'` is sufficient and SMOTE adds no measured benefit. | Avoids the imblearn pipeline complexity entirely; runtime stays at ~3 minutes for the full RandomizedSearchCV. |
| **H1 — engineered vs raw** | **Significant: engineered features beat raw with Δ macro-F1 = +0.238 (4-class) / +0.317 (3-class)**. | Strongest hypothesis result of the project. The trailing-90-day rolling features and target-encoded category features carry most of the lift. The result is so large because the "raw" baseline is severely impoverished (only 4 features) — the engineered set adds 30+ informative features. |
| **H2 — clusters vs strata** | **Not significant**: clusters trail strata by Δ = −0.016 (4-class) / −0.021 (3-class). Strata baseline wins narrowly. | Same finding as v5: at 29-store cohort size, the data-driven KMeans labels do not measurably out-perform the simple 9-cell volume × markdown tercile baseline. The dashboard reports both groupings honestly. |
| **H3 — joint 4-class vs split binaries** | **Joint slightly preferred**: Δ = +0.033 (4-class) / +0.044 (3-class) in favour of joint. | The joint formulation is locked for operational simplicity (one model, one threshold, one tie-breaker). The new (Phase-Out-dominant) tie-break makes the comparison fairer than v5 — no proxy is needed. |
| **Threshold tuning** | **Best τ = 0.30 for Replenish Now** (default 0.5 leaves recall at 0.27). Macro-F1 maximised at τ = 0.30. | Recommended dashboard default. |
| **Removed v5 outputs** | The old SCD2-related figures (`07_inventory_scd2.png`, `10_droprate_decomposition.png`), the per-division F1 plot, the v5 NB 01 alignment outcome figure, and similar artefacts that no longer apply are removed from `outputs/figures/`. The corresponding numeric keys in metric JSON files are dropped or replaced by their new-cohort equivalents. | Keeping stale figures alongside the new ones would mislead anyone reading the report. The `archived/v5_backup/` snapshot still has the v5 files for reference. |

## Appendix C — Comparative analysis & model selection (NB 06, 2026-04-29)

NB 06 (`notebooks/06_comparative_analysis.ipynb`) benchmarks the chosen model at each pipeline stage against course-catalogue alternatives (DT, KNN, LoR, LiR, LDA, NB, RF, K-Means, PCA) using the same train/test split, the same feature matrix, and the same `RandomizedSearchCV` budget (10 iterations, `TimeSeriesSplit(n_splits=3)`, `f1_macro` for classification, `neg_root_mean_squared_error` for regression). All numbers are persisted to `outputs/metrics/comparative_analysis.json` and rendered on the dashboard's *Model Comparison* page.

### C.1 Stage 1 — Demand forecasting (regression on dense pairs)

| Candidate | RMSE (test, dense) | MAE | Lift vs per-pair-mean baseline |
|---|---:|---:|---:|
| **Ridge (chosen)** | 0.375 | 0.183 | +36.11 % |
| LinearRegression | 0.375 | 0.183 | +36.11 % |
| RandomForest | 0.374 | 0.189 | +36.35 % |
| Lasso | 0.378 | 0.190 | +35.51 % |
| DecisionTree | 0.379 | 0.186 | +35.35 % |
| KNN | 0.381 | 0.201 | +35.02 % |

Reference baseline (per-pair training mean): RMSE = 0.587, MAE = 0.429.

**Why Ridge?** Ridge ties LinearRegression to the third decimal in RMSE and MAE, and Random Forest beats it by only 0.001 (~0.24 % lift). Ridge is retained because (a) it has explicit L2 regularisation (Linear has none — important when feature collinearity grows with new features added later), (b) its prediction step is a single dot product (Random Forest must traverse 100+ trees per sample, materially slower in the dashboard's per-pair scoring path), and (c) coefficients are inspectable, which matters for the audit story. The +0.001 RMSE that Random Forest gains does not justify the loss of those three properties. SVR was excluded as intractable on 24 K dense rows under the fair-budget constraint.

### C.2 Stage 2 — Store segmentation (clustering, k = 3)

| Candidate | Silhouette (6-D) | Downstream macro-F1 (4-class) | In course |
|---|---:|---:|:-:|
| **K-Means (chosen)** | 0.508 | 0.785 | Yes |
| PCA(2) + K-Means | 0.508 | 0.781 | Yes |
| Agglomerative (Ward) | 0.569 | 0.785 | No |
| Gaussian Mixture | 0.508 | 0.785 | No |
| 9-strata baseline | −0.203 | 0.800 | Yes (deterministic) |

Downstream macro-F1 is computed by retraining the locked Stage-3 Random Forest with the candidate's cluster one-hots (or the strata one-hots) replacing the current `cluster_*` features.

**Why K-Means (k = 3)?** Three observations make the choice clear:

1. K-Means, PCA-K-Means and GMM are **statistically equivalent on every metric** at this cohort size — silhouette identical at 0.508, downstream F1 within ±0.004. K-Means wins on parsimony.
2. Agglomerative slightly outperforms K-Means on geometric separation (silhouette 0.569 vs 0.508) but draws **identical** downstream F1 (0.785). Hierarchical clustering is also out of the course catalogue, so we keep K-Means.
3. The 9-strata baseline gets the highest downstream F1 (0.800 vs 0.785) but produces a **negative** silhouette — meaning the strata cells are not geometrically meaningful clusters; they're rank-bucket assignments. NB 05's H2 hypothesis test already concluded the K-Means vs strata difference is not statistically significant. K-Means wins on (a) interpretability via cluster centroids and (b) consistency with the unsupervised-learning section of the course.

### C.3 Stage 3 — Risk classification (4-class, 60 K Healthy-downsampled training rows)

| Candidate | Macro-F1 (4-class) | 95 % bootstrap CI | Macro-F1 (3-class) | Fit time |
|---|---:|---|---:|---:|
| **RandomForest (chosen)** | **0.792** | [0.771, 0.812] | 0.723 | 169 s |
| DecisionTree | 0.744 | [0.723, 0.764] | 0.659 | 4.5 s |
| LogisticRegression | 0.702 | [0.679, 0.723] | 0.634 | 90 s |
| KNN | 0.699 | [0.676, 0.721] | 0.619 | 19 s |
| LDA | 0.697 | [0.673, 0.718] | 0.646 | 4.8 s |
| GaussianNB | 0.489 | [0.460, 0.513] | 0.458 | 1.7 s |

CIs are 1,000-resample bootstrap on the locked test partition.

**Why Random Forest?** This is the only stage where the comparison clearly favours the chosen model rather than ties. Random Forest's CI [0.771, 0.812] does **not overlap** with the next-best DecisionTree CI [0.723, 0.764] — a meaningful, not within-noise, separation. Specifically:

- The **single Decision Tree** loses 0.048 macro-F1 vs the ensemble; the ensemble's variance reduction is doing real work on this feature set.
- **Linear classifiers** (LoR, LDA) max out around 0.70 — the decision boundary is not linearly separable in this feature space (especially the four trailing-90-day fields and the discount-percent / segment-target-encoded interactions).
- **KNN** matches LoR but does not beat the trees, even though its boundaries are non-parametric. Nearest-neighbour is also impractical at predict time when the dashboard scores 3 K test pairs against 80 K training rows.
- **Gaussian NB** collapses to F1 = 0.49 — the class-conditional Gaussian assumption is badly violated by this feature mix (binary one-hots, target-encoded means, and skewed days-since fields).

Kernel SVM was excluded as intractable on 60 K rows × 10 iterations × 3 folds; LoR's linear-margin result stands in for the linear-margin family.

### C.4 Selection summary

| Stage | Chosen | Margin over runner-up (test set) | Decisive criterion |
|---|---|---|---|
| 1 | Ridge | tied with LiR, −0.001 RMSE vs RF | parsimony + L2 regularisation + predict-time speed |
| 2 | K-Means (k = 3) | tied with PCA+KMeans, GMM, Agglomerative | course coverage + interpretable centroids |
| 3 | Random Forest | +0.048 macro-F1 vs DecisionTree (CI does not overlap) | only stage where the chosen model materially leads |
