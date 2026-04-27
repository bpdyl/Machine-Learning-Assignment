# Inventory Risk — End-to-End ML Pipeline + Dashboard

Implementation of the Machine Learning assignment described in
[`proposal_v5.tex`](proposal_v5.tex) and the wireframe locked in
[`ml_assignment_prd.md`](ml_assignment_prd.md).

The system answers, for every (Store, SKU) pair on a given as-of date:

> *Is this pair **Healthy**, does it need to **Replenish Now**, is it a **Clearance Risk**, or should we **Phase Out**?*

A 3-stage pipeline (demand forecasting → store segmentation → 4-class risk
classifier) feeds an interactive Streamlit dashboard that an operations
executive can use to triage their inventory each day.

---

## Repository layout

```
.
├── proposal_v5.tex              Original assignment proposal
├── ml_assignment_prd.md         Wireframe / locked design decisions
├── notebooks/                   NB 00 → NB 05 (run in order)
├── scripts/                     Notebook-builder scripts (build_nb01.py …)
├── outputs/                     Pipeline artefacts (parquet, joblib, JSON, PNG)
├── app/                         Streamlit dashboard
│   ├── app.py                   Page 1 — Executive Summary (entry point)
│   ├── pages/
│   │   ├── 2_Store_Explorer.py
│   │   ├── 3_SKU_Deep_Dive.py
│   │   └── 4_Model_Performance.py
│   ├── helpers.py               Cached data loaders + utilities
│   └── config.py                Colours, paths, thresholds
└── requirements.txt
```

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

---

## Run the pipeline

Run the notebooks in order. Each one writes its outputs to `outputs/` and
relies only on artefacts produced by earlier notebooks.

```bash
jupyter lab notebooks/
```

| # | Notebook                          | What it does                                                                   |
|---|-----------------------------------|--------------------------------------------------------------------------------|
| 0 | `00_eda.ipynb`                    | Exploratory data analysis (sales + inventory)                                  |
| 1 | `01_data_preprocessing.ipynb`     | Densify daily grain, carry-forward inventory, train/test split, write features |
| 2 | `02_stage1_demand_forecasting.ipynb` | Ridge regression on dense-tier pairs, training-mean for sparse tier            |
| 3 | `03_stage2_segmentation.ipynb`    | K-Means store clustering (k=3) + 9-strata baseline                              |
| 4 | `04_stage3_classification.ipynb`  | Random Forest 4-class risk classifier with weekly Monday sampling              |
| 5 | `05_evaluation_hypothesis.ipynb`  | Bootstrap CIs, permutation importance, ablations H1–H3                          |

Full sequential run: ≈ 60 minutes on a 16 GB laptop.

---

## Launch the dashboard

```bash
streamlit run app/app.py
```

Open <http://localhost:8501>. Four pages are wired through Streamlit's
file-based routing:

| Page                          | Question it answers                                                |
|-------------------------------|--------------------------------------------------------------------|
| 1 — **Executive Summary**     | What's at risk *right now* and what should I do today?             |
| 2 — **Store Explorer**        | How is store *X* performing, and what's its inventory posture?     |
| 3 — **SKU Deep Dive**         | What is the model saying about this specific store-SKU pair, and why? |
| 4 — **Model Performance**     | How well does the pipeline work, and is each design decision justified? |

The dashboard is **read-only**: it loads pre-computed artefacts from
`outputs/` (predictions, metrics, hypothesis-test results, fitted models for
permutation importance). It never re-trains or runs SMOTE inside the app.

If a page shows *"Cannot load `<path>`. Run NB N first."*, run the
corresponding notebook to generate the missing artefact.

---

## Quadrant interpretation

| Quadrant         | Inventory | Demand trend | Action                                            |
|------------------|-----------|--------------|---------------------------------------------------|
| Healthy          | Sufficient | Stable / rising | None — will sell through                        |
| Replenish Now    | Low       | Rising       | Place reorder this week                           |
| Clearance Risk   | High      | Falling      | Apply markdown tier 1; review tier 2 in 14 days   |
| Phase Out        | Low       | Falling      | Do not replenish; let inventory drain             |

The two binary signals come from actual historical outcomes — stockout in
the next 14 days and any markdown sale in the next 60 days — not from
deterministic rules on the input features (no target leakage).

When both binaries fire, the **first-event wins** rule disambiguates: if the
markdown happened first → Phase Out; otherwise the SKU had a brief stockout
and is reclassified as Replenish Now (PRD Appendix B).

---

## Headline test-set numbers (from NB 05)

| Metric                                            | Value | Status                |
|---------------------------------------------------|-------|-----------------------|
| Stage 1 RMSE reduction vs naïve baseline          | 3.1%  | Below PRD targets     |
| Stage 2 Silhouette (k=3)                          | 0.312 | Acceptable            |
| Stage 3 4-class macro-F1                          | 0.470 | Below (Phase Out drag) |
| Stage 3 3-class macro-F1 (excl Phase Out)         | 0.626 | Acceptable            |
| Stage 3 **Replenish Now recall**                  | 0.653 | **Acceptable** (≥ 0.60 minimum) |
| Stage 3 Weighted F1                               | 0.869 | —                     |

Read [`ml_assignment_prd.md` § Appendix B](ml_assignment_prd.md) for the
locked design decisions and the discussion of why the 4-class headline is
below the PRD's primary target (the Phase Out class is statistically
unrescuable: 14 test observations, 0 predictions).

---

## Reproducibility

All randomness is controlled by `random_state=42`. Each notebook has a
metadata cell stating its purpose, inputs, outputs, and runtime. Running
NB 00 → NB 05 twice in fresh kernels produces byte-equivalent JSONs and
value-equivalent parquet/joblib files (modulo non-deterministic library
internals where applicable).
