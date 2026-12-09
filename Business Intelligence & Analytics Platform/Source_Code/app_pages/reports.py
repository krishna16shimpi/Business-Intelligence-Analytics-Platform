"""Page 9: Reports & Exports — Board-Style Executive PDF & CSV Data Package."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import query_df
from core.insights import generate_executive_insights
from core.logging_utils import log_audit
from reports.board_report import build_executive_board_pdf
from utils.helpers import (
    cached_anomalies,
    cached_executive_kpis,
    cached_forecast,
    cached_ml_bundle,
    cached_segmentation,
)

start_d = st.session_state.resolved_start_date
end_d = st.session_state.resolved_end_date
regions = tuple(st.session_state.global_regions)
segments = tuple(st.session_state.global_segments)
buster = st.session_state.refresh_counter
user = st.session_state.vbi_user

# Build regional dataframe respecting filters
where_parts = ["date >= CAST(? AS DATE)", "date <= CAST(? AS DATE)"]
params: list = [start_d, end_d]
if regions:
    ph = ", ".join(["?"] * len(regions))
    where_parts.append(f"region_name IN ({ph})")
    params.extend(regions)
if segments:
    ph = ", ".join(["?"] * len(segments))
    where_parts.append(f"segment IN ({ph})")
    params.extend(segments)
where_sql = "WHERE " + " AND ".join(where_parts)

regional_df = query_df(
    f"""
    SELECT
        region_name,
        COUNT(DISTINCT order_id) AS orders,
        ROUND(SUM(revenue), 2) AS revenue,
        ROUND(SUM(gross_profit), 2) AS gross_profit,
        ROUND(SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100.0, 2) AS margin_pct
    FROM vw_sales_enriched
    {where_sql}
    GROUP BY region_name
    ORDER BY revenue DESC
    """,
    params,
)

col_pdf, col_csv = st.columns([1.2, 1.0], gap="large")

with col_pdf:
    with st.container(border=True):
        st.markdown("### :material/picture_as_pdf: Board-Style Executive PDF Report")
        st.write(
            "Compiles live KPI scorecards, AI executive summary, regional revenue & margin tables, "
            "RFM customer segmentation, 6-month forecast metrics, top detected anomalies, and board recommendations."
        )
        if st.button("Generate Executive Board PDF", type="primary", icon=":material/auto_stories:", key="gen_board_pdf_btn"):
            with st.spinner("Assembling Executive Board Digest PDF..."):
                kpis = cached_executive_kpis(start_d, end_d, regions, segments, cache_buster=buster)
                seg_res = cached_segmentation(6, cache_buster=buster)
                fc_res = cached_forecast("revenue", 6, "All Regions", cache_buster=buster)
                anom_res = cached_anomalies(cache_buster=buster)
                ml_bundle = cached_ml_bundle(cache_buster=buster)
                high_risk = int((ml_bundle["ml"]["scored_customers"]["churn_probability"] >= 0.50).sum())
                insights = generate_executive_insights(
                    kpis=kpis,
                    anomalies_count=anom_res["total_anomalies"],
                    critical_anomalies=anom_res["critical_count"],
                    high_risk_customers=high_risk,
                    forecast_6m_revenue=fc_res["forecast_total"],
                    username=user["username"],
                )
                pdf_bytes = build_executive_board_pdf(
                    kpis=kpis,
                    insights=insights,
                    regional_df=regional_df,
                    segment_df=seg_res["segment_summary"],
                    forecast_summary=fc_res,
                    anomalies_df=anom_res["anomalies"],
                )
                st.session_state["latest_board_pdf"] = pdf_bytes
                log_audit(user["username"], user["role"], "EXPORT_BOARD_PDF", "Reports & Exports", "SUCCESS", f"bytes={len(pdf_bytes)}")

        if "latest_board_pdf" in st.session_state:
            st.success(f"Executive Board PDF ready ({len(st.session_state['latest_board_pdf']) / 1024:.1f} KB).", icon=":material/check_circle:")
            st.download_button(
                "Download Executive Board Report (PDF)",
                data=st.session_state["latest_board_pdf"],
                file_name="VantageBI_Executive_Board_Report.pdf",
                mime="application/pdf",
                width="stretch",
                icon=":material/download:",
            )

with col_csv:
    with st.container(border=True):
        st.markdown("### :material/table_chart: Analytical CSV Datasets")
        st.write("Download clean, warehouse-joined CSV extracts for downstream finance or audit workflows.")

        dataset_choice = st.selectbox(
            "Select Analytical Extract",
            options=[
                "Sales Enriched (Orders & Margins)",
                "Finance Summary (P&L & Cash Flow)",
                "Marketing Performance (ROAS & CAC)",
                "Operations Health (Fulfillment & Inventory)",
                "Customer 360 & Churn Features",
            ],
            key="rep_csv_choice",
        )
        view_map = {
            "Sales Enriched (Orders & Margins)": "SELECT * FROM vw_sales_enriched LIMIT 5000",
            "Finance Summary (P&L & Cash Flow)": "SELECT * FROM vw_finance_summary ORDER BY date DESC LIMIT 5000",
            "Marketing Performance (ROAS & CAC)": "SELECT * FROM vw_marketing_performance ORDER BY date DESC LIMIT 5000",
            "Operations Health (Fulfillment & Inventory)": "SELECT * FROM vw_operations_health ORDER BY date DESC LIMIT 5000",
            "Customer 360 & Churn Features": "SELECT * FROM vw_customer_360 ORDER BY customer_id",
        }
        preview_df = query_df(view_map[dataset_choice])
        st.caption(f"Previewing {len(preview_df):,} rows across {len(preview_df.columns)} columns.")
        st.download_button(
            f"Download {dataset_choice.split('(')[0].strip()} (CSV)",
            data=preview_df.to_csv(index=False).encode("utf-8"),
            file_name=f"vantagebi_{dataset_choice.split('(')[0].strip().lower().replace(' ', '_')}.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )

st.space("small")

with st.container(border=True):
    st.markdown("**Regional performance preview included in Executive Digest**")
    st.dataframe(regional_df, hide_index=True, width="stretch", alt="Regional sales revenue and gross margin summary")
