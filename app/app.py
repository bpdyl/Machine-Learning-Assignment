"""Page 1 — Executive Summary.

Entry point for `streamlit run app/app.py`. Subsequent pages live under
`app/pages/`.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `from helpers import ...` and `from config import ...` from sibling files
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_TITLE,
    DEFAULT_AS_OF_DATE,
    PAGE_ICON,
    QUADRANT_COLOURS,
    QUADRANT_DESCRIPTIONS,
    QUADRANT_ORDER,
    TOP_N_ACTION_TABLE,
)
from helpers import (
    available_divisions,
    available_test_dates,
    explain_prediction,
    fmt_count,
    fmt_money,
    predictions_at_date,
    quadrant_kpi_dollars,
    recommended_action,
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Header + filters
# ---------------------------------------------------------------------------
st.title(APP_TITLE)
st.caption(
    "How is my inventory doing right now, and what should I act on today? "
    "All numbers come from the test-window predictions in "
    "`outputs/predictions/risk_predictions.parquet`."
)

dates = available_test_dates()
divs = available_divisions()
default_idx = next((i for i, d in enumerate(dates)
                    if d == pd.to_datetime(DEFAULT_AS_OF_DATE)),
                   len(dates) - 1)

c1, c2 = st.columns([2, 3])
with c1:
    as_of = st.select_slider(
        "As-of date",
        options=dates,
        value=dates[default_idx],
        format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d"),
        help="Move the slider to see how risk evolves through the test window.",
    )
with c2:
    # Single-division cohort (Apparel & Footwear) — show as info chip only.
    st.markdown(
        f"<div style='padding:10px 14px; border-radius:6px;"
        f"background:#eef2ff; color:#3730a3; font-weight:600;"
        f"margin-top:24px;'>Division: {' · '.join(divs)}</div>",
        unsafe_allow_html=True,
    )
    selected_divs = list(divs)

df = predictions_at_date(as_of, divisions=selected_divs)

if df.empty:
    st.info("No predictions match the current filter combination.")
    st.stop()


# ---------------------------------------------------------------------------
# 4 KPI cards
# ---------------------------------------------------------------------------
counts = df["predicted_quadrant"].value_counts().to_dict()
total = len(df)
dollars = quadrant_kpi_dollars(df)

st.markdown(" ")
kpi_cols = st.columns(4)
kpi_meta = [
    ("Healthy",        "Book inventory value",  "ok"),
    ("Replenish Now",  "Lost-sales risk",       "warn"),
    ("Clearance Risk", "Revenue at risk",       "warn"),
    ("Phase Out",      "Inventory tied up",     "info"),
]
for col, (q, dollar_label, _) in zip(kpi_cols, kpi_meta):
    n = counts.get(q, 0)
    pct = (n / total * 100) if total else 0
    col.markdown(
        f"""
        <div style="border-left: 6px solid {QUADRANT_COLOURS[q]};
                    background: #f9fafb;
                    padding: 12px 14px;
                    border-radius: 8px;
                    height: 110px;">
            <div style="color:#6b7280; font-size:12px; font-weight:600;
                        text-transform:uppercase; letter-spacing:0.05em;">
                {q}
            </div>
            <div style="font-size:26px; font-weight:700; color:#111827;
                        line-height:1.1; margin-top:4px;">
                {fmt_count(n)} <span style="font-size:12px; font-weight:500;
                color:#6b7280;">SKUs ({pct:.1f}%)</span>
            </div>
            <div style="color:#374151; font-size:13px; margin-top:6px;">
                {dollar_label}: <strong>{fmt_money(dollars.get(q, 0))}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Risk Distribution donut + Division Breakdown stacked bar
# ---------------------------------------------------------------------------
st.markdown("##  ")
chart_left, chart_right = st.columns(2)

with chart_left:
    st.subheader("Risk Distribution")
    donut_df = (
        df["predicted_quadrant"].value_counts()
        .rename_axis("quadrant").reset_index(name="count")
    )
    donut_df["quadrant"] = pd.Categorical(donut_df["quadrant"],
                                          categories=QUADRANT_ORDER, ordered=True)
    donut_df = donut_df.sort_values("quadrant")
    fig_donut = px.pie(
        donut_df, values="count", names="quadrant",
        color="quadrant", color_discrete_map=QUADRANT_COLOURS,
        hole=0.55,
    )
    fig_donut.update_traces(
        textposition="inside",
        textinfo="label+percent",
        sort=False,
        hovertemplate="<b>%{label}</b><br>%{value} SKUs<br>%{percent}<extra></extra>",
    )
    fig_donut.update_layout(
        showlegend=True,
        margin=dict(t=20, b=20, l=10, r=10),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15),
    )
    st.plotly_chart(fig_donut, width='stretch')

with chart_right:
    st.subheader("Category Breakdown")
    cat_col = "Product Category" if "Product Category" in df.columns else "Product Division"
    bar_df = (
        df.groupby([cat_col, "predicted_quadrant"], observed=True)
        .size()
        .reset_index(name="count")
    )
    bar_df["predicted_quadrant"] = pd.Categorical(
        bar_df["predicted_quadrant"], categories=QUADRANT_ORDER, ordered=True,
    )
    fig_bar = px.bar(
        bar_df, x=cat_col, y="count",
        color="predicted_quadrant", color_discrete_map=QUADRANT_COLOURS,
        category_orders={"predicted_quadrant": QUADRANT_ORDER},
        text_auto=True,
    )
    fig_bar.update_layout(
        barmode="stack",
        xaxis_title="",
        yaxis_title="SKU count",
        margin=dict(t=20, b=20, l=10, r=10),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, title=""),
    )
    st.plotly_chart(fig_bar, width='stretch')


# ---------------------------------------------------------------------------
# Action Console — top action lists
# ---------------------------------------------------------------------------
st.markdown("##  ")
st.subheader("Action Console")
st.caption(
    f"The {TOP_N_ACTION_TABLE} most-urgent items in each action quadrant. "
    "Click any row's caret in **SKU** to drill into the SKU Deep Dive."
)


def _action_table(df_q: pd.DataFrame, sort_cols: list[tuple[str, bool]],
                  display_cols: list[tuple[str, str]]) -> pd.DataFrame:
    if df_q.empty:
        return df_q
    sort_keys = [c for c, _ in sort_cols]
    sort_asc = [a for _, a in sort_cols]
    df_q = df_q.sort_values(sort_keys, ascending=sort_asc).head(TOP_N_ACTION_TABLE).copy()
    out_cols, rename_map = [], {}
    for src, label in display_cols:
        out_cols.append(src)
        rename_map[src] = label
    return df_q[out_cols].rename(columns=rename_map)


def _why_chip(row, prob_col: str) -> str:
    contribs = explain_prediction(row["Store"], row["Product No"],
                                  row["Transaction Date"], top_n=2)
    if not contribs:
        return ""
    return " · ".join(f"{c['feature']} ({c['contribution_pct']}%)"
                      for c in contribs)


rep_left, cl_right = st.columns(2)
with rep_left:
    st.markdown("**Top to Replenish Now** — sorted by DOS asc, prob desc")
    rep = df[df["predicted_quadrant"] == "Replenish Now"].copy()
    if rep.empty:
        st.success("No items currently flagged for replenishment.")
    else:
        rep["Why"] = rep.apply(lambda r: _why_chip(r, "prob_replenish_now"), axis=1)
        rep["Action"] = rep.apply(
            lambda r: recommended_action("Replenish Now", r.get("DOS")), axis=1)
        cat_col = "Product Category" if "Product Category" in rep.columns else "Product Division"
        table_rep = _action_table(
            rep,
            sort_cols=[("DOS", True), ("prob_replenish_now", False)],
            display_cols=[
                ("Store", "Store"),
                ("Product No", "SKU"),
                (cat_col, "Category"),
                ("DOS", "DOS"),
                ("trend_ratio", "Trend"),
                ("prob_replenish_now", "Prob"),
                ("Action", "Action"),
                ("Why", "Why"),
            ],
        )
        st.dataframe(
            table_rep,
            width='stretch', hide_index=True,
            column_config={
                "DOS": st.column_config.NumberColumn(format="%.1f"),
                "Trend": st.column_config.NumberColumn(format="%.2f"),
                "Prob": st.column_config.ProgressColumn(
                    "Prob", format="%.2f", min_value=0, max_value=1.0),
            },
        )

with cl_right:
    st.markdown("**Top Clearance Risk** — sorted by prob desc, value desc")
    cl = df[df["predicted_quadrant"] == "Clearance Risk"].copy()
    if cl.empty:
        st.success("No items currently flagged for clearance.")
    else:
        cl["value_at_risk"] = (cl["qty_on_hand_clean"].fillna(0)
                               * cl["unit_price"].fillna(0))
        cl["Why"] = cl.apply(lambda r: _why_chip(r, "prob_clearance_risk"), axis=1)
        cl["Action"] = cl.apply(
            lambda r: recommended_action("Clearance Risk"), axis=1)
        cat_col = "Product Category" if "Product Category" in cl.columns else "Product Division"
        table_cl = _action_table(
            cl,
            sort_cols=[("prob_clearance_risk", False), ("value_at_risk", False)],
            display_cols=[
                ("Store", "Store"),
                ("Product No", "SKU"),
                (cat_col, "Category"),
                ("qty_on_hand_clean", "Qty"),
                ("value_at_risk", "Value"),
                ("prob_clearance_risk", "Prob"),
                ("Action", "Action"),
                ("Why", "Why"),
            ],
        )
        st.dataframe(
            table_cl,
            width='stretch', hide_index=True,
            column_config={
                "Qty": st.column_config.NumberColumn(format="%.0f"),
                "Value": st.column_config.NumberColumn(format="$%,.0f"),
                "Prob": st.column_config.ProgressColumn(
                    "Prob", format="%.2f", min_value=0, max_value=1.0),
            },
        )


# ---------------------------------------------------------------------------
# Footer / quadrant legend
# ---------------------------------------------------------------------------
with st.expander("How are quadrants defined?"):
    legend_cols = st.columns(4)
    for col, q in zip(legend_cols, QUADRANT_ORDER):
        col.markdown(
            f"<span style='display:inline-block; width:14px; height:14px; "
            f"background:{QUADRANT_COLOURS[q]}; border-radius:3px; "
            f"margin-right:6px;'></span><strong>{q}</strong>",
            unsafe_allow_html=True,
        )
        col.caption(QUADRANT_DESCRIPTIONS[q])
