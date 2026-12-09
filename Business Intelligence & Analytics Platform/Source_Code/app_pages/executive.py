"""Page 1: Executive Overview — Unified SaaS Command Center."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import query_df
from core.insights import generate_executive_insights
from utils.helpers import (
    cached_anomalies,
    cached_executive_kpis,
    cached_forecast,
    cached_ml_bundle,
)
from utils.styling import render_card_header, render_empty_state

start_d = st.session_state.resolved_start_date
end_d = st.session_state.resolved_end_date
regions = tuple(st.session_state.global_regions)
segments = tuple(st.session_state.global_segments)
buster = st.session_state.refresh_counter
user = st.session_state.vbi_user

# Build dynamic filter SQL helper
where_clauses = ["date >= CAST(? AS DATE)", "date <= CAST(? AS DATE)"]
params: list = [start_d, end_d]
if regions:
    ph = ", ".join(["?"] * len(regions))
    where_clauses.append(f"region_name IN ({ph})")
    params.extend(regions)
if segments:
    ph = ", ".join(["?"] * len(segments))
    where_clauses.append(f"segment IN ({ph})")
    params.extend(segments)
where_sales = "WHERE " + " AND ".join(where_clauses)

where_fin_clauses = ["date >= CAST(? AS DATE)", "date <= CAST(? AS DATE)"]
params_fin: list = [start_d, end_d]
if regions:
    ph = ", ".join(["?"] * len(regions))
    where_fin_clauses.append(f"region_name IN ({ph})")
    params_fin.extend(regions)
where_fin = "WHERE " + " AND ".join(where_fin_clauses)

# Load KPIs and monthly sparklines
kpis = cached_executive_kpis(start_d, end_d, regions, segments, cache_buster=buster)
monthly_sales = query_df(
    f"""
    SELECT
        year_month,
        ROUND(SUM(revenue), 2) AS revenue,
        ROUND(SUM(gross_profit), 2) AS gross_profit,
        COUNT(DISTINCT order_id) AS orders
    FROM vw_sales_enriched
    {where_sales}
    GROUP BY year_month
    ORDER BY year_month
    """,
    params,
)

if monthly_sales.empty:
    render_empty_state(
        "No matching business activity",
        "Adjust the global time window, region, or segment filters above to restore executive metrics.",
    )
    st.stop()

rev_spark = monthly_sales["revenue"].tolist()
gp_spark = monthly_sales["gross_profit"].tolist()
ord_spark = monthly_sales["orders"].tolist()

# Row 1: Certified KPI Bento Grid (with sparklines + semantic badges)
with st.grid(4, row_height=148, gap="medium"):
    st.metric(
        ":green[:material/verified:] Recognized Revenue",
        kpis["revenue"]["formatted"],
        f"{kpis['gross_margin']['formatted']} Gross Margin",
        border=True,
        height="stretch",
        chart_data=rev_spark,
        chart_type="area",
        help=kpis["revenue"]["description"],
    )
    st.metric(
        ":green[:material/verified:] Net Profit",
        kpis["net_profit"]["formatted"],
        f"EBITDA {kpis['ebitda']['formatted']}",
        border=True,
        height="stretch",
        chart_data=gp_spark,
        chart_type="line",
        help=kpis["net_profit"]["description"],
    )
    st.metric(
        ":green[:material/verified:] Total Orders",
        kpis["total_orders"]["formatted"],
        f"AOV {kpis['average_order_value']['formatted']}",
        border=True,
        height="stretch",
        chart_data=ord_spark,
        chart_type="bar",
        help=kpis["total_orders"]["description"],
    )
    st.metric(
        ":green[:material/verified:] Churn & Retention",
        kpis["churn_rate"]["formatted"],
        f"LTV {kpis['customer_lifetime_value']['formatted']} · ROAS {kpis['return_on_ad_spend']['formatted']}",
        delta_color="off",
        border=True,
        height="stretch",
        help=kpis["churn_rate"]["description"],
    )

st.space("small")

# Row 2: Revenue & Gross Profit Trend (ECharts) + Regional Breakdown (ECharts)
col_trend, col_region = st.columns([1.45, 1.0], gap="medium")

with col_trend:
    with st.container(border=True):
        sql_trend = f"SELECT year_month, SUM(revenue) AS revenue, SUM(gross_profit) AS gross_profit FROM vw_sales_enriched {where_sales} GROUP BY year_month ORDER BY year_month"
        render_card_header(
            "Revenue & gross profit trajectory",
            "Monthly recognized revenue vs. gross margin contribution",
            certified=True,
            metric_key="revenue",
            sql_preview=sql_trend,
            key_prefix="exec_trend",
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "dataset": {"source": monthly_sales},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "dataZoom": [{"type": "inside"}],
                "series": [
                    {
                        "type": "bar",
                        "name": "Gross Profit",
                        "encode": {"x": "year_month", "y": "gross_profit"},
                        "itemStyle": {"color": "#38BDF8", "opacity": 0.75},
                    },
                    {
                        "type": "line",
                        "name": "Revenue",
                        "smooth": True,
                        "encode": {"x": "year_month", "y": "revenue"},
                        "lineStyle": {"width": 3, "color": "#7C3AED"},
                        "itemStyle": {"color": "#7C3AED"},
                    },
                ],
            },
            height=330,
            alt="Monthly recognized revenue and gross profit trajectory across the selected window",
            key="exec_rev_trend_chart",
        )

with col_region:
    with st.container(border=True):
        reg_df = query_df(
            f"""
            SELECT
                region_name AS region,
                ROUND(SUM(revenue), 2) AS revenue,
                ROUND(SUM(gross_profit), 2) AS gross_profit,
                COUNT(DISTINCT order_id) AS orders
            FROM vw_sales_enriched
            {where_sales}
            GROUP BY region_name
            ORDER BY revenue DESC
            """,
            params,
        )
        render_card_header(
            "Regional revenue mix",
            "Contribution by geographic hub",
            certified=True,
            metric_key="gross_profit",
            key_prefix="exec_reg",
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item", "valueFormatter": "dollar"},
                "legend": {"bottom": 0},
                "dataset": {"source": reg_df},
                "series": [
                    {
                        "type": "pie",
                        "radius": ["46%", "74%"],
                        "center": ["50%", "44%"],
                        "encode": {"itemName": "region", "value": "revenue"},
                        "label": {"show": True, "position": "inside", "formatter": "{d}%", "color": "#F8FAFC", "fontWeight": "bold"},
                    }
                ],
            },
            height=330,
            alt="Donut breakdown of recognized revenue across geographic regions",
            key="exec_region_donut",
        )

st.space("small")

# Row 3: Channel Marketing ROAS & Spend + Category Performance + AI Executive Insights
col_mkt, col_cat = st.columns(2, gap="medium")

with col_mkt:
    with st.container(border=True):
        ch_df = query_df(
            f"""
            SELECT
                channel_name AS channel,
                ROUND(SUM(spend), 2) AS spend,
                ROUND(SUM(attributed_revenue), 2) AS attributed_revenue,
                ROUND(SUM(attributed_revenue) / NULLIF(SUM(spend), 0), 2) AS roas
            FROM vw_marketing_performance
            {where_fin}
            GROUP BY channel_name
            ORDER BY attributed_revenue DESC
            """,
            params_fin,
        )
        render_card_header(
            "Channel marketing spend vs. attributed revenue",
            "Cross-channel return on ad spend (ROAS)",
            certified=True,
            metric_key="return_on_ad_spend",
            key_prefix="exec_ch",
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "dataset": {"source": ch_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {"type": "bar", "name": "Ad Spend", "encode": {"x": "channel", "y": "spend"}},
                    {"type": "bar", "name": "Attributed Revenue", "encode": {"x": "channel", "y": "attributed_revenue"}},
                ],
            },
            height=300,
            alt="Marketing ad spend versus attributed revenue across channels",
            key="exec_mkt_chart",
        )

with col_cat:
    with st.container(border=True):
        cat_df = query_df(
            f"""
            SELECT
                category,
                ROUND(SUM(revenue), 2) AS revenue,
                ROUND(SUM(gross_profit), 2) AS gross_profit,
                SUM(units) AS units
            FROM vw_sales_enriched
            {where_sales}
            GROUP BY category
            ORDER BY revenue ASC
            """,
            params,
        )
        render_card_header(
            "Product line performance",
            "Net revenue and gross profit by product category",
            certified=True,
            metric_key="average_order_value",
            key_prefix="exec_cat",
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "dataset": {"source": cat_df},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [
                    {"type": "bar", "name": "Revenue", "encode": {"x": "revenue", "y": "category"}},
                    {"type": "bar", "name": "Gross Profit", "encode": {"x": "gross_profit", "y": "category"}},
                ],
            },
            height=300,
            alt="Horizontal bar comparison of revenue and gross profit by product category",
            key="exec_cat_chart",
        )

st.space("small")

# Row 4: AI-Powered Executive Brief (grounded in real calculated metrics)
with st.container(border=True):
    with st.skeleton(height=190):
        anom_res = cached_anomalies(cache_buster=buster)
        ml_bundle = cached_ml_bundle(cache_buster=buster)
        fc_res = cached_forecast("revenue", 6, "All Regions", cache_buster=buster)
        high_risk_cnt = int((ml_bundle["ml"]["scored_customers"]["churn_probability"] >= 0.50).sum())
        insights = generate_executive_insights(
            kpis=kpis,
            anomalies_count=anom_res["total_anomalies"],
            critical_anomalies=anom_res["critical_count"],
            high_risk_customers=high_risk_cnt,
            forecast_6m_revenue=fc_res["forecast_total"],
            username=user["username"],
        )

        badge_type = ":green-badge[External GenAI]" if insights["is_external_ai"] else ":violet-badge[Local Analytics Engine]"
        st.markdown(f"#### :material/auto_awesome: Executive intelligence brief &nbsp; {badge_type}")
        c_left, c_right = st.columns([1.2, 1.0], gap="large")
        with c_left:
            st.markdown("**Monthly & Weekly Performance Synthesis**")
            st.write(insights["monthly_summary"])
            st.write(insights["weekly_summary"])
        with c_right:
            st.markdown("**Strategic Action Items & Retention Focus**")
            st.info(insights["retention_recommendation"], icon=":material/recommend:")
            for rec in insights["recommendations"]:
                st.markdown(f"- {rec}")
