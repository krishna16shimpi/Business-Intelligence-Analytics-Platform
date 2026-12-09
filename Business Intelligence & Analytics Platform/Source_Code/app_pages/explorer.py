"""Page 3: Self-Service Data Explorer — No-Code SQL Generator, Charts, CSV & Saved Reports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import query_df
from core.logging_utils import log_audit
from core.metrics import (
    build_semantic_sql,
    format_metric_value,
    load_semantic_dimensions,
    load_semantic_metrics,
)
from utils.helpers import (
    cached_filter_options,
    load_saved_reports,
    save_report_config,
)
from utils.styling import render_empty_state

metrics_def = load_semantic_metrics()
dims_def = load_semantic_dimensions()
filter_opts = cached_filter_options(st.session_state.refresh_counter)
user = st.session_state.vbi_user

# Load Saved Reports Quick Bar
saved_reports = load_saved_reports()
with st.container(border=True):
    c_saved, c_apply = st.columns([3.0, 1.0], vertical_alignment="bottom")
    saved_names = [r["name"] for r in saved_reports]
    chosen_saved = c_saved.selectbox("Load Saved Report Template", options=saved_names, key="exp_saved_select")
    if c_apply.button("Load Template", width="stretch", icon=":material/folder_open:"):
        tpl = next((r for r in saved_reports if r["name"] == chosen_saved), None)
        if tpl:
            st.session_state["exp_metrics_ms"] = [m for m in tpl["metrics"] if m in metrics_def]
            st.session_state["exp_dim_sel"] = tpl.get("dimension", "region")
            st.session_state["exp_limit_num"] = int(tpl.get("limit", 100))
            st.rerun()

# Self-Service Builder Controls
with st.container(border=True):
    st.markdown("**Self-Service Query Builder**")
    c1, c2, c3, c4 = st.columns([1.8, 1.0, 0.8, 0.8], gap="medium")

    base_tables = sorted({m["base_table"] for m in metrics_def.values()})
    sel_table = c1.selectbox(
        "Analytical Subject Area",
        options=base_tables,
        format_func=lambda t: t.replace("vw_", "").replace("_", " ").title(),
        key="exp_subject_sel",
    )
    table_metrics = [k for k, v in metrics_def.items() if v["base_table"] == sel_table]

    default_ms = [m for m in st.session_state.get("exp_metrics_ms", []) if m in table_metrics] or table_metrics[:2]
    sel_metrics = c1.multiselect(
        "Select Business Metrics",
        options=table_metrics,
        default=default_ms,
        format_func=lambda k: metrics_def[k]["display_name"],
        key="exp_metrics_ms",
    )

    if not sel_metrics:
        st.warning("Select at least one business metric to generate a query.")
        st.stop()

    avail_dims = metrics_def[sel_metrics[0]].get("supported_dimensions", ["region"])
    dim_default = st.session_state.get("exp_dim_sel", avail_dims[0])
    if dim_default not in avail_dims:
        dim_default = avail_dims[0]
    sel_dim = c2.selectbox(
        "Group By Dimension",
        options=avail_dims,
        index=avail_dims.index(dim_default),
        format_func=lambda d: dims_def.get(d, {}).get("display_name", d.title()),
        key="exp_dim_sel",
    )

    sort_dir = c3.selectbox("Sort Order", options=["Descending", "Ascending"], key="exp_sort_dir")
    row_limit = c4.number_input("Row Limit", min_value=5, max_value=1000, value=100, step=10, key="exp_limit_num")

    # Granular Filters Row
    f1, f2, f3, f4 = st.columns(4, gap="small")
    f_reg = f1.multiselect("Filter Regions", options=filter_opts["regions"], default=st.session_state.global_regions, key="exp_f_reg")
    f_prod = f2.multiselect("Filter Products", options=filter_opts["products"], key="exp_f_prod") if sel_table == "vw_sales_enriched" else []
    f_chan = f3.multiselect("Filter Channels", options=filter_opts["channels"], key="exp_f_chan") if sel_table in {"vw_sales_enriched", "vw_marketing_performance", "vw_customer_360"} else []
    f_seg = f4.multiselect("Filter Segments", options=filter_opts["segments"], default=st.session_state.global_segments, key="exp_f_seg") if sel_table in {"vw_sales_enriched", "vw_customer_360"} else []

    d_col1, d_col2 = st.columns(2)
    exp_start = d_col1.date_input("Start Date", value=pd.to_datetime(st.session_state.resolved_start_date).date(), key="exp_start_dt")
    exp_end = d_col2.date_input("End Date", value=pd.to_datetime(st.session_state.resolved_end_date).date(), key="exp_end_dt")

if exp_start > exp_end:
    st.error("Invalid date range: Start Date must precede End Date.")
    st.stop()

sql_gen, params_gen, _ = build_semantic_sql(
    sel_metrics,
    dimension_key=sel_dim,
    start_date=str(exp_start),
    end_date=str(exp_end),
    regions=f_reg,
    products=f_prod,
    channels=f_chan,
    segments=f_seg,
    sort_by=sel_metrics[0],
    sort_desc=(sort_dir == "Descending"),
    limit=int(row_limit),
)

res_df = query_df(sql_gen, params_gen)
log_audit(user["username"], user["role"], "EXPLORER_QUERY", "Data Explorer", "SUCCESS", f"metrics={sel_metrics}, dim={sel_dim}, rows={len(res_df)}")

# Display Results: Generated SQL + Visualization + Table + Save/Export
tab_viz, tab_table, tab_sql = st.tabs(["Interactive Visualization", "Resulting Data Table", "Generated DuckDB SQL"])

with tab_viz:
    if res_df.empty:
        render_empty_state("Empty query result", "No rows matched the current filter combination.")
    else:
        chart_kind = st.segmented_control("Chart Type", options=["Bar", "Line", "Area"], default="Bar", required=True, key="exp_chart_kind")
        echarts_type = "line" if chart_kind in ("Line", "Area") else "bar"
        series = []
        for mk in sel_metrics:
            s_item = {"type": echarts_type, "name": metrics_def[mk]["display_name"], "encode": {"x": sel_dim, "y": mk}}
            if chart_kind == "Area":
                s_item["areaStyle"] = {"opacity": 0.22}
            series.append(s_item)

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "dataset": {"source": res_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 20 if len(res_df) > 8 else 0}},
                "yAxis": {"type": "value"},
                "dataZoom": [{"type": "inside"}],
                "series": series,
            },
            height=360,
            alt="Self-service explorer chart comparing selected metrics across the chosen dimension",
            key="exp_main_chart",
        )

        # Automatic key insight summary from actual query result
        top_row = res_df.iloc[0]
        primary_m = sel_metrics[0]
        top_val = format_metric_value(top_row[primary_m], metrics_def[primary_m]["format"])
        st.info(
            f"Key Insight: Across **{len(res_df)}** grouped {sel_dim} records, **{top_row[sel_dim]}** ranks #1 for "
            f"**{metrics_def[primary_m]['display_name']}** at **{top_val}**.",
            icon=":material/lightbulb:",
        )

with tab_table:
    if res_df.empty:
        render_empty_state("No rows returned", "Adjust filters and try again.")
    else:
        st.dataframe(res_df, hide_index=True, width="stretch", height=360, alt="Self-service explorer query result table")
        csv_bytes = res_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Query Results (CSV)",
            data=csv_bytes,
            file_name=f"vantagebi_explorer_{sel_dim}.csv",
            mime="text/csv",
            icon=":material/download:",
        )

with tab_sql:
    st.markdown("**Auto-Generated Parameterized DuckDB SQL**")
    st.code(sql_gen, language="sql")
    if params_gen:
        st.caption(f"Bound Parameters: `{params_gen}`")

# Save Report Form
with st.container(border=True):
    with st.form("save_report_form", border=False):
        sc1, sc2 = st.columns([3.0, 1.0], vertical_alignment="bottom")
        report_name = sc1.text_input("Save Current Configuration As", placeholder="e.g., Q4 Enterprise Margin Review")
        submitted = sc2.form_submit_button("Save Report", width="stretch", icon=":material/bookmark_add:")
        if submitted:
            if not report_name.strip():
                st.warning("Enter a report name before saving.")
            else:
                save_report_config(
                    {
                        "name": report_name.strip(),
                        "metrics": sel_metrics,
                        "dimension": sel_dim,
                        "limit": int(row_limit),
                    }
                )
                st.success(f"Saved report template '{report_name.strip()}'.")
