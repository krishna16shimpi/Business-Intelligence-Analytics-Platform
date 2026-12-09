"""Page 4: Customer Segmentation — RFM Analysis & KMeans Behavioral Clustering."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.helpers import cached_segmentation
from utils.styling import render_empty_state, style_plotly_dark

buster = st.session_state.refresh_counter

with st.skeleton(height=420):
    seg_res = cached_segmentation(n_clusters=6, cache_buster=buster)

cust_df = seg_res["customers"].copy()
summary_df = seg_res["segment_summary"].copy()

# Apply global region/account_segment filters if active
if st.session_state.global_regions:
    cust_df = cust_df[cust_df["region_name"].isin(st.session_state.global_regions)]
if st.session_state.global_segments:
    cust_df = cust_df[cust_df["account_segment"].isin(st.session_state.global_segments)]

if cust_df.empty:
    render_empty_state("No customers match active filters", "Reset global region or segment filters to view RFM clusters.")
    st.stop()

# Top KPI Cards
with st.grid(4, row_height=130, gap="medium"):
    st.metric("Total Clustered Accounts", f"{len(cust_df):,}", "KMeans (k=6) · StandardScaler", border=True, height="stretch")
    st.metric("Silhouette Quality Score", f"{seg_res['silhouette_score']:.3f}", "Log-RFM Feature Space", border=True, height="stretch")
    champ_row = summary_df[summary_df["rfm_segment"] == "Champions"]
    champ_rev = f"${champ_row['total_revenue'].iloc[0]:,.0f}" if not champ_row.empty else "$0"
    st.metric("Champions Revenue Share", champ_rev, f"{champ_row['revenue_share_pct'].iloc[0]:.1f}% of Total" if not champ_row.empty else "", border=True, height="stretch")
    risk_cnt = int(cust_df[cust_df["rfm_segment"].isin(["At Risk", "Hibernating"])].shape[0])
    st.metric("At-Risk + Hibernating", f"{risk_cnt:,}", "Priority Retention Cohort", border=True, height="stretch")

st.space("small")

# Charts Row: Segment Distribution & Revenue + 3D RFM Cluster Space
col_left, col_right = st.columns([1.05, 1.2], gap="medium")

with col_left:
    with st.container(border=True):
        st.markdown("**Segment size & revenue contribution**")
        st.caption("Hover slices or bars to compare customer volume and cumulative revenue across the 6 RFM clusters.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "dataset": {"source": summary_df[["rfm_segment", "customer_count", "total_revenue"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                "yAxis": [
                    {"type": "value", "name": "Revenue ($)"},
                    {"type": "value", "name": "Customers"},
                ],
                "series": [
                    {
                        "type": "bar",
                        "name": "Total Revenue ($)",
                        "yAxisIndex": 0,
                        "encode": {"x": "rfm_segment", "y": "total_revenue"},
                        "itemStyle": {"color": "#7C3AED"},
                    },
                    {
                        "type": "line",
                        "name": "Customers",
                        "yAxisIndex": 1,
                        "smooth": True,
                        "encode": {"x": "rfm_segment", "y": "customer_count"},
                        "itemStyle": {"color": "#38BDF8"},
                    },
                ],
            },
            height=340,
            alt="Comparison of total revenue and customer count across the six RFM segments",
            key="seg_bar_line",
        )

with col_right:
    with st.container(border=True):
        st.markdown("**3D RFM behavioral cluster geometry**")
        st.caption("Recency (days), Frequency (orders), and Monetary Value ($) colored by assigned KMeans segment.")
        color_map = {k: v["color"] for k, v in seg_res["segment_metadata"].items()}
        fig3d = px.scatter_3d(
            cust_df.sample(min(len(cust_df), 600), random_state=42),
            x="Recency",
            y="Frequency",
            z="Monetary",
            color="rfm_segment",
            color_discrete_map=color_map,
            hover_data=["customer_name", "region_name", "ltv"],
            opacity=0.82,
        )
        fig3d = style_plotly_dark(fig3d, height=340)
        fig3d.update_traces(marker=dict(size=4))
        st.plotly_chart(
            fig3d,
            width="stretch",
            alt="3D scatter plot of customer Recency, Frequency, and Monetary clusters",
            key="seg_3d_scatter",
        )

st.space("small")

# Segment Playbooks & Elbow Diagnostics
tab_play, tab_cust, tab_elbow = st.tabs(["Segment Playbooks & KPIs", "Customer-Level Cluster Table", "KMeans Elbow & Silhouette"])

with tab_play:
    for _, row in summary_df.iterrows():
        with st.container(border=True):
            c_name, c_stats, c_strat = st.columns([1.0, 1.3, 1.7], vertical_alignment="center")
            c_name.markdown(f"#### {row['rfm_segment']}")
            c_name.caption(row["description"])
            c_stats.markdown(
                f"**{int(row['customer_count']):,} accounts** ({row['revenue_share_pct']:.1f}% rev)  \n"
                f"Avg Recency: `{row['avg_recency']:.0f}d` · Avg Orders: `{row['avg_frequency']:.1f}` · "
                f"Churn: `{row['churn_rate']*100:.1f}%`"
            )
            c_strat.info(f"**Recommended Playbook:** {row['recommended_strategy']}", icon=":material/campaign:")

with tab_cust:
    seg_filter = st.multiselect(
        "Filter RFM Segments",
        options=summary_df["rfm_segment"].tolist(),
        default=summary_df["rfm_segment"].tolist(),
        key="seg_table_ms",
    )
    view_df = cust_df[cust_df["rfm_segment"].isin(seg_filter)][
        ["customer_id", "customer_name", "rfm_segment", "region_name", "Recency", "Frequency", "Monetary", "ltv", "nps_score", "churn_flag"]
    ].sort_values("Monetary", ascending=False)
    st.dataframe(view_df, hide_index=True, width="stretch", height=360, alt="Customer-level RFM segment assignment table")
    st.download_button(
        "Export Segmented Customers (CSV)",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name="vantagebi_rfm_segments.csv",
        mime="text/csv",
        icon=":material/download:",
    )

with tab_elbow:
    elbow_df = seg_res["elbow_df"]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "dataset": {"source": elbow_df},
            "xAxis": {"type": "category"},
            "yAxis": [
                {"type": "value", "name": "Inertia"},
                {"type": "value", "name": "Silhouette"},
            ],
            "series": [
                {"type": "line", "name": "Inertia", "yAxisIndex": 0, "encode": {"x": "k", "y": "inertia"}, "itemStyle": {"color": "#7C3AED"}},
                {"type": "bar", "name": "Silhouette Score", "yAxisIndex": 1, "encode": {"x": "k", "y": "silhouette"}, "itemStyle": {"color": "#10B981", "opacity": 0.7}},
            ],
        },
        height=300,
        alt="KMeans inertia elbow curve and silhouette score across k=2 to k=8",
        key="seg_elbow_chart",
    )
