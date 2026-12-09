"""Page 2: KPI Deep Dive — Semantic Layer Explorer across all 33 Certified & Operational Metrics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import query_df
from core.metrics import (
    build_semantic_sql,
    format_metric_value,
    load_semantic_dimensions,
    load_semantic_metrics,
)
from utils.styling import render_card_header, render_empty_state

metrics_def = load_semantic_metrics()
dims_def = load_semantic_dimensions()

start_d = st.session_state.resolved_start_date
end_d = st.session_state.resolved_end_date
regions = st.session_state.global_regions
segments = st.session_state.global_segments

# Category Filter + Metric Selector
categories = sorted({m["category"] for m in metrics_def.values()})
selected_cat = st.segmented_control(
    "KPI Domain",
    options=["All Domains"] + categories,
    default="All Domains",
    required=True,
    key="kpi_domain_seg",
)

filtered_metrics = {
    k: v
    for k, v in metrics_def.items()
    if selected_cat == "All Domains" or v["category"] == selected_cat
}

# Build live scorecard table for all metrics in selected domain
score_rows = []
for mkey, meta in filtered_metrics.items():
    sql, params, _ = build_semantic_sql(
        [mkey],
        dimension_key=None,
        start_date=start_d,
        end_date=end_d,
        regions=regions,
        segments=segments,
        limit=1,
    )
    df_val = query_df(sql, params)
    raw = 0.0 if df_val.empty or pd.isna(df_val.iloc[0][mkey]) else float(df_val.iloc[0][mkey])
    score_rows.append(
        {
            "metric_key": mkey,
            "Metric": meta["display_name"],
            "Category": meta["category"],
            "Value": format_metric_value(raw, meta["format"]),
            "Raw": raw,
            "Certified": "Certified" if meta.get("certified") else "Standard",
            "Target": meta["target_direction"].title(),
            "Base View": meta["base_table"],
        }
    )

score_df = pd.DataFrame(score_rows)

# Interactive Drill-Down Workbench
col_sel1, col_sel2 = st.columns([1.3, 1.0], gap="medium")
with col_sel1:
    metric_keys_list = list(filtered_metrics.keys())
    chosen_key = st.selectbox(
        "Select KPI for Dimensional Breakdown",
        options=metric_keys_list,
        format_func=lambda k: f"{metrics_def[k]['display_name']} ({metrics_def[k]['category']})",
        key="kpi_deep_dive_select",
    )

chosen_meta = metrics_def[chosen_key]
supported_dims = chosen_meta.get("supported_dimensions", ["region"])

with col_sel2:
    chosen_dim = st.selectbox(
        "Break Down By Dimension",
        options=supported_dims,
        format_func=lambda d: dims_def.get(d, {}).get("display_name", d.title()),
        key="kpi_deep_dive_dim",
    )

sql_drill, params_drill, _ = build_semantic_sql(
    [chosen_key],
    dimension_key=chosen_dim,
    start_date=start_d,
    end_date=end_d,
    regions=regions,
    segments=segments,
    limit=100,
)
drill_df = query_df(sql_drill, params_drill)

c_chart, c_meta = st.columns([1.6, 1.0], gap="medium")

with c_chart:
    with st.container(border=True):
        render_card_header(
            f"{chosen_meta['display_name']} by {dims_def.get(chosen_dim, {}).get('display_name', chosen_dim)}",
            chosen_meta["description"],
            certified=chosen_meta.get("certified", False),
            metric_key=chosen_key,
            sql_preview=sql_drill,
            key_prefix="kpi_dd",
        )
        if drill_df.empty:
            render_empty_state("No data for selection", "Broaden global filters to view KPI breakdown.")
        else:
            is_time = chosen_dim in ("date", "month", "quarter", "year")
            chart_type = "line" if is_time else "bar"
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": drill_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 25 if len(drill_df) > 8 else 0}},
                    "yAxis": {"type": "value"},
                    "dataZoom": [{"type": "inside"}],
                    "series": [
                        {
                            "type": chart_type,
                            "smooth": is_time,
                            "name": chosen_meta["display_name"],
                            "encode": {"x": chosen_dim, "y": chosen_key},
                            "itemStyle": {"color": "#7C3AED"},
                        }
                    ],
                },
                height=340,
                alt=f"{chosen_meta['display_name']} broken down by {chosen_dim}",
                key="kpi_dd_chart",
            )

with c_meta:
    with st.container(border=True):
        st.markdown("**Semantic Definition & Formula**")
        st.code(chosen_meta["expression"], language="sql")
        st.caption(f"Base Table: `{chosen_meta['base_table']}` · Aggregation: `{chosen_meta['aggregation']}` · Format: `{chosen_meta['format']}`")
        if not drill_df.empty:
            st.dataframe(
                drill_df,
                hide_index=True,
                height=240,
                width="stretch",
                alt=f"Tabular breakdown of {chosen_meta['display_name']} by {chosen_dim}",
            )

st.space("small")

with st.container(border=True):
    st.markdown(f"**Complete Semantic KPI Catalog ({len(score_df)} metrics shown · 33 total defined in YAML)**")
    st.dataframe(
        score_df[["Metric", "Category", "Value", "Certified", "Target", "Base View"]],
        hide_index=True,
        width="stretch",
        height=380,
        alt="Semantic layer catalog displaying calculated values across all business KPIs",
    )
