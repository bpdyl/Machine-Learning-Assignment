# Eligible Stores & SKUs — Sampling Methodology

**Scope:** ML dataset prep for the joint stockout / overstock classification project.

**Source data:** Retail dataset from a multi-brand fashion retailer.
- Sales table — 10,522,612 rows, 17 columns, 327 distinct transaction dates (2025-06-01 → 2026-04-24).
- Inventory table — 23,576,250 rows, 18 columns (period snapshots).

**Output files** (released on Zenodo: <https://doi.org/10.5281/zenodo.19784493>):
- `retail_sales_ml_apl.csv` — 125,751 rows.
- `retail_inventory_ml_apl.csv` — 284,755 rows.
- Eligible stores: 40 stores + eligibility metrics + strata labels.
- Eligible SKUs: 2,326 SKUs + eligibility metrics + cum share.

Implementation notebook: `retail_ml_dataset_prep_footwear_mix.ipynb` (replaces the prior `retail_ml_dataset_prep_apparel_plus.ipynb`).

---

## 1. Division scope — the retail rationale

The classifier targets a joint 2 × 2 outcome: `Stockout Occurred × Markdown Required`. Both outcomes must be present at non-trivial base rates, otherwise SMOTE and class weights cannot rescue the minority class.

A prior 3-apparel scope (`Heritage Apparel + Femme Apparel + Junior Apparel`) hit a structural floor: it produced a 14-day stockout base rate of only 0.68% — apparel does not stock out at scale because retailers over-stock and clear via markdowns. Per-division base rates across all 14 divisions confirm this is a category-level property, not a sampling artifact:

| Division | Pairs | Stockout 14d | Markdown 60d |
|---|---:|---:|---:|
| **Scholar Footwear** | 5,249 | **4.50%** | 2.84% |
| Heritage Footwear | 10,085 | 3.91% | 1.50% |
| **Femme Footwear** | 2,236 | **3.40%** | **3.49%** |
| Toddler Footwear | 2,795 | 3.33% | 1.82% |
| Newborn Footwear | 2,366 | 2.32% | 2.83% |
| Accent Underlayer | 2,253 | 1.69% | 1.29% |
| Accent Bags | 341 | 1.47% | 3.52% |
| Heritage Apparel | 15,602 | 1.39% | 3.40% |
| Accent Socks | 1,915 | 0.78% | 7.15% |
| **Junior Apparel** | 1,317 | 0.68% | **10.33%** |
| Femme Apparel | 1,761 | 0.51% | 6.93% |
| Accent Miscellany | 410 | 0.49% | 7.80% |
| Accent Hats | 2,687 | 0.37% | 7.11% |
| Promo Gifts | 1 | 0.00% | 0.00% |

Two structural patterns emerge:

1. **Footwear stocks out 5–9× more often than apparel.** Footwear has discrete size SKUs (size 7, 8, 9, …); a popular shoe in size 9 hitting zero is structurally common. Stockout density is highest in Scholar Footwear (4.50%), Heritage Footwear (3.91%), and Femme Footwear (3.40%).
2. **Apparel has the markdown signal.** Apparel divisions cluster at 3–10% markdown, with Junior Apparel at 10.33% — the highest single-axis markdown rate in the catalog.

The two signals live in different parts of the catalog. A division mix must pull from both halves.

**Selected mix (Option B):**

| Division | Pairs | Stockout 14d | Markdown 60d | Role |
|---|---:|---:|---:|---|
| **Scholar Footwear** | 5,249 | 4.50% | 2.84% | Primary stockout driver (largest, highest stockout rate) |
| **Femme Footwear** | 2,236 | 3.40% | 3.49% | Most balanced division in the catalog |
| **Junior Apparel** | 1,317 | 0.68% | 10.33% | Markdown signal booster (offsets footwear's lower-side markdown rates) |

Pair-weighted expected base rates: ~3.6% stockout, ~4.1% markdown. Both well above the SMOTE-friendly threshold (~2%) without any label-loosening tricks.

**Scope filters applied before eligibility:**

| # | Filter | Rationale |
|---|---|---|
| 1 | `"Product Division" IN ('Scholar Footwear','Femme Footwear','Junior Apparel')` | Cross-category mix: stockouts come from size-discrete footwear; markdowns come from long-tail apparel. |
| 2 | `"Store Type" = 'Retail Storefront'` (inventory only) | Stockout at a Distribution Center is not the same event as at a retail store. Other store types map to ecommerce / warehouse channels and are out of scope. |
| 3 | Full 327-day range retained | No temporal trimming; transaction-date grain preserved. |

---

## 2. Candidate stores

```sql
SELECT DISTINCT s."Store"
FROM retail_sales s
JOIN retail_inventory i
  ON i."Store" = s."Store" AND i."Store Type" = 'Retail Storefront'
WHERE s."Product Division" IN ('Scholar Footwear','Femme Footwear','Junior Apparel')
```

**Result:** 370 candidate stores.

---

## 3. Store eligibility rules

Computed per candidate store over the full date window, restricted to the three in-scope divisions.

| Metric | Formula | Rule |
|---|---|---|
| `months_active` | `COUNT(DISTINCT DATE_TRUNC('MONTH', "Transaction Date"))` | `≥ 10` of 11 months |
| `active_days` | `COUNT(DISTINCT "Transaction Date")` | `≥ 200` days (≈ 60% of 327) |
| `distinct_skus_in_scope` | `COUNT(DISTINCT "Product No")` | `≥ 100` |
| `total_qty_in_scope` | `SUM("Qty Sold")` | `> 0` |
| `return_ratio` | `SUM(qty where Is Return=1) / SUM(qty)` | `≤ 0.5` |

Every eligible store must also appear in the inventory table as `Retail Storefront` for the same divisions.

**Funnel:** 370 candidate → **356 eligible** (same eligibility count as the prior apparel pool — the hard-cutoff rules are category-agnostic).

---

## 4. Store stratification & sampling (target = 40)

### Rationale for the stratification axes

Random sampling from the eligible pool would over-represent the mode of any single axis and deprive Stage 2 clustering of behavioural diversity. We therefore stratify on two orthogonal axes and proportionally sample within cells.

**First axis — Volume tercile** (by `total_revenue`): guarantees the sample spans high- / mid- / low-revenue stores.

**Second axis — Markdown-intensity tercile** (by `markdown_share = clearance+MD qty / total qty`): this is the axis the classifier actually needs coverage on. Earlier attempts with channel-bias or division-mix as the second axis collapsed (both correlated with revenue; all stores ended up in one bucket). Markdown intensity has genuine cross-store variance and remains the right second axis for the new mix.

**Note on stockout-density stratification:** Footwear's higher overall stockout density (3.40–4.50% vs. apparel's 0.5–1.4%) means stockout signal will not collapse into a single stratum regardless of how we stratify. Stratifying explicitly on a third axis (stockout incidence) is therefore unnecessary; the natural footwear-density floor delivers stockout coverage. Markdown remains the harder signal to spread evenly, so it gets the explicit stratification slot.

Observed tercile bands on the new candidate pool:

| Tercile | Stores | markdown_share range | Avg markdown_share |
|---|---:|---|---:|
| Low | 119 | 2.51% – 7.70% | 6.25% |
| Med | 119 | 7.74% – 12.03% | 9.68% |
| High | 118 | 12.09% – 35.11% | 18.79% |

Low vs High average ratio = **18.79 / 6.25 ≈ 3.0×** — comfortably above the 1.5–2× threshold. Markdown-intensity stratification stands; no fallback to stockout-tercile needed.

### Strata definition and sampling

`stratum = volume_bucket || ' | MD-' || markdown_bucket` (up to 9 cells).

For each stratum with count `stratum_n` out of total `total_n` eligible stores, target draw is:

```text
target_n = GREATEST(2, ROUND(40 * stratum_n / total_n))
```

Within each stratum, we pick `target_n` stores using `ROW_NUMBER() OVER (PARTITION BY stratum ORDER BY HASH(store))` — a deterministic pseudo-random order.

### Observed result

All 9 strata populated with at least 4 stores each; sampling hit the 40-store target exactly.

| Stratum | Stores sampled |
|---|---:|
| High \| MD-High | 5 |
| High \| MD-Med | 5 |
| High \| MD-Low | 4 |
| Med \| MD-High | 4 |
| Med \| MD-Med | 4 |
| Med \| MD-Low | 5 |
| Low \| MD-High | 4 |
| Low \| MD-Med | 5 |
| Low \| MD-Low | 4 |
| **Total** | **40** |

---

## 5. Candidate SKUs

```sql
SELECT DISTINCT "Product No"
FROM retail_sales
WHERE "Product Division" IN ('Scholar Footwear','Femme Footwear','Junior Apparel')
  AND "Store" IN (SELECT store FROM eligible_stores)
```

Only SKUs that actually sold in a sampled store enter the pool.

---

## 6. SKU eligibility rules

Computed per candidate SKU, restricted to the sampled stores.

| Metric | Formula | Rule |
|---|---|---|
| `months_active` | `COUNT(DISTINCT DATE_TRUNC('MONTH', "Transaction Date"))` | `≥ 3` months |
| `stores_sold_in` | `COUNT(DISTINCT "Store")` | `≥ 5` of the sampled stores |
| `total_qty` | `SUM("Qty Sold")` | `> 0` |
| `has_inventory_rows` | `EXISTS` a matching row in the inventory table (Retail Storefront, same divisions, sampled stores) | required |

SKUs passing all rules form the eligible-SKU base pool.

---

## 7. Pareto top-80% revenue per Division

Within each Division, SKUs ordered by `total_revenue DESC`, cumulative share computed; keep every SKU with `cum_share ≤ 0.80` plus the first SKU that crosses the threshold. The threshold was raised from an initial 0.70 after the first-pass run produced an under-target markdown rate — see §10 for the before/after comparison.

**Threshold rationale.** 70% retains the SKUs that generate the bulk of revenue while excluding the very-long-tail SKUs that have too few sales events to support reliable per-SKU forecasting. With the new division mix, the surviving SKU pool will be smaller than the prior apparel run (Scholar Footwear has 5,249 pairs vs. Heritage Apparel's 15,602; Femme Footwear has 2,236 pairs vs. Femme Apparel's 1,761). If the resulting SKU pool is below ~1,500 total, raise the threshold to 0.80 to preserve sample size — document the adjustment.

**Observed result (Pareto threshold 0.80):**

| Division | SKUs kept | Top cumulative share |
|---|---:|---:|
| Scholar Footwear | 881 | 0.8003 |
| Femme Footwear | 714 | 0.8003 |
| Junior Apparel | 731 | 0.8000 |
| **Total** | **2,326** | — |

Note: the 0.70 threshold initially produced 1,685 SKUs but the resulting 60-day markdown rate was 1.55% (below the 2% target). Raising the threshold to 0.80 adds 641 long-tail SKUs (+38%) which markdown more frequently, lifting the markdown base rate to 3.80% — see §10 for the full before/after comparison.

---

## 8. Final materialization

```sql
-- Pseudocode for final filtering (actual implementation in Python/pandas)
sales_ml = retail_sales[
    (retail_sales["Product Division"].isin(['Scholar Footwear','Femme Footwear','Junior Apparel']))
    & (retail_sales["Store"].isin(eligible_stores))
    & (retail_sales["Product No"].isin(eligible_skus))
]

inventory_ml = retail_inventory[
    (retail_inventory["Store Type"] == 'Retail Storefront')
    & (retail_inventory["Product Division"].isin(['Scholar Footwear','Femme Footwear','Junior Apparel']))
    & (retail_inventory["Store"].isin(eligible_stores))
    & (retail_inventory["Product No"].isin(eligible_skus))
]

# Exported as:
#   retail_sales_ml_apl.csv
#   retail_inventory_ml_apl.csv
```

**Result:**

| File | Rows | Stores | SKUs | Dates |
|---|---:|---:|---:|---:|
| `retail_sales_ml_apl.csv` | 125,751 | 40 | 2,326 | 326 (2025-06-01 → 2026-04-24) |
| `retail_inventory_ml_apl.csv` | 284,755 | 40 | 2,326 | — |

---

## 9. Validation checks

Record observed values after Phase 2 SQL run.

| Check | Target | Observed |
|---|---|---|
| Division split present | 3 divisions | Scholar FW 881 / Femme FW 714 / Junior Apparel 731 SKUs ✓ |
| SKU cumulative share within Division | 0.80 ≤ share < 0.81 (threshold raised per §7) | 0.8003 / 0.8003 / 0.8000 ✓ |
| Store count | ≈ 40 | **40** ✓ |
| All 9 strata populated | yes (≥ 2 stores each) | **9 / 9, min 4** ✓ |
| Distinct transaction dates preserved | close to source (327) | 326 ✓ |
| **14-day forward stockout base rate** | **≥ 2.0%** | **5.06%** ✓ |
| **60-day forward markdown base rate** | **≥ 2.0%** | **3.80%** ✓ |
| Heritage-style dominance | largest division ≤ 70% of rows | Scholar FW ≈ 60% ✓ |
| Sales row division split | — | Scholar FW ≈ 60% / Femme FW ≈ 24% / Junior Apparel ≈ 15% |

---

## 10. Design decisions and trade-offs

### Why this division mix (Option B)

A prior 3-apparel scope (`Heritage Apparel + Femme Apparel + Junior Apparel`) hit a structural floor: 14-day stockout base rate of 0.68% — too low for SMOTE. The cross-catalog base-rate audit (§1 table) showed footwear is where stockout signal lives, so we re-evaluated the mix.

Three candidate footwear-aware mixes were compared against the prior apparel-only scope:

| Mix | Composition | Pairs | Stockout 14d (est.) | Markdown 60d (est.) | Largest div share |
|---|---|---:|---:|---:|---:|
| **Option B (chosen)** | Scholar FW + Femme FW + Junior Apparel | 8,802 | **~3.6%** | **~4.1%** | ~60% (Scholar FW) |
| Option A | Scholar FW + Heritage FW + Femme FW | 17,570 | ~3.9% | ~2.1% | ~57% (Heritage FW) |
| Option C | Scholar FW + Femme FW + Heritage Apparel | 23,087 | ~2.0% | ~3.2% | ~68% (Heritage Apparel) |
| Prior (apparel-only) | Heritage Apparel + Femme Apparel + Junior Apparel | — | 0.68% | 1.83% | 87% (Heritage Apparel) |

Option B selection rationale:
- **Both base rates above 3.5%** without any label-loosening tricks (window widening, near-stockout proxies, weekly aggregation). The signals come from the data, not from definition manipulation.
- **Cross-category mix tells a stronger methodology story:** stockouts concentrate in size-discrete footwear (size 7, 8, 9, …), markdowns concentrate in long-tail apparel (over-stocking + clearance). The classifier handles both, which is the whole point of the joint formulation.
- **Natural division balance.** Largest division is ~60% of pairs, vs. the prior run's 87%. Heritage-style dominance is eliminated without any per-division row-budget engineering.

Option A was rejected for being footwear-only — markdown rate of ~2.1% is acceptable but the project narrative narrows to footwear-only retail, losing generalizability. Option C was rejected for re-introducing Heritage Apparel dominance.

### What this change makes unnecessary

The prior version of this document proposed a "stockout signal recovery plan" (window widening from 14 to 30 days, weekly aggregation, near-stockout proxy with `Qty on hand ≤ 2`, division-level class weights). With Option B, **none of these are needed at the trimming or labeling stage**. The strict 14-day window with `Qty on hand = 0` definition stands. SMOTE remains as belt-and-braces for the residual class skew.

If Phase 2 SQL run produces unexpectedly low base rates (< 2% on either axis), revisit:
- Pareto threshold raise (0.70 → 0.80) to retain more long-tail SKUs (which tend to stock out more frequently).
- Permissive stockout definition (`Qty on hand ≤ 2`) as a fallback only.
- Stratification axis swap (markdown → stockout) if footwear's markdown distribution is too flat to support tercile stratification.

### Post-run review — Pareto threshold raised 0.70 → 0.80

The initial 0.70 Pareto run produced a healthy stockout rate (8.29%) but a below-threshold 60-day markdown rate of 1.55%. Two factors drove the markdown shortfall:

1. The Pareto top-70% SKU filter retains the best-selling SKUs in each division — which are, by construction, the SKUs that markdown *least*. Long-tail SKUs (which markdown most) were excluded.
2. Junior Apparel's outsized 10.33% division-level markdown rate is applied to the smallest pair share (14.99%), so its contribution to the aggregate is diluted.

The pre-authorised fallback (raise Pareto threshold from 0.70 to 0.80) was executed and evaluated on the same 20% sample:

| Metric | 0.70 | **0.80 (chosen)** |
|---|---:|---:|
| SKUs | 1,685 | **2,326** (+641, +38%) |
| Sales rows | 106,018 | **125,751** (+19%) |
| Inventory rows | 237,679 | **284,755** (+20%) |
| Stockout 14-d | 8.29% | **5.06%** (still 2.5× the 2% target) |
| Markdown 60-d | 1.55% | **3.80%** (1.9× the 2% target) |

**Decision:** 0.80 adopted. Both outcome axes are now comfortably above the 2% SMOTE threshold with only a modest 19% increase in data footprint. The materialized tables listed in §8 reflect the 0.80 threshold.

---

## 11. Reproducibility

- Stratified sampling is deterministic (`HASH(store)` ordering); re-running produces the same sampled-store set.
- Pareto selection is deterministic given revenue ranking.
- To change sample size or Pareto threshold, edit the stratification `target_n` formula and the `cum_share <= 0.80` threshold, then re-run.
- The prior apparel-only run is preserved in version control as `proposal_v4.tex`for traceability.
