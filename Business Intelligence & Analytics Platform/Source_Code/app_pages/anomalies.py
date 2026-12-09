"""Page 7: Anomaly Detection — Rolling Z-Score & Isolation Forest Multi-KPI Monitor."""

from __future__ import annotations

import streamlit as st

from core.anomaly_detection import MONITORED_KPIS
from utils.helpers import cached_anomalies
from utils.styling import render_empty_state

buster = st.session_state.refresh_counter

with st.container(border=True):
    c1, c2, c3 = st.columns(3, gap="medium")
    z_thresh = c1.slider("Rolling Z-Score Threshold", min_value=2.0, max_value=4.0, value=2.6, step=0.1, key="anom_z_slider")
    contam = c2.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.06, value=0.025, step=0.005, key="anom_contam_slider")
    kpi_inspect = c3.selectbox(
        "Inspect KPI Series",
        options=list(MONITORED_KPIS.keys()),
        format_func=lambda k: MONITORED_KPIS[k]["label"],
        key="anom_kpi_sel",
    )

with st.skeleton(height=360):
    res = cached_anomalies(z_threshold=z_thresh, contamination=contam, cache_buster=buster)

anom_df = res["anomalies"]
ts_df = res["daily_timeseries"].copy()
ts_df["date_str"] = ts_df["date"].dt.strftime("%Y-%m-%d")

with st.grid(4, row_height=125, gap="medium"):
    st.metric("Total Flagged Events", f"{res['total_anomalies']:,}", "Combined Z-Score + Isolation Forest", border=True, height="stretch")
    st.metric("Critical Severity Alerts", f"{res['critical_count']:,}", "Immediate Investigation", border=True, height="stretch")
    st.metric("Rolling Z-Score Hits", f"{res['z_count']:,}", f"|Z| >= {z_thresh:.1f} (14d window)", border=True, height="stretch")
    st.metric("Isolation Forest Outliers", f"{res['iso_count']:,}", f"7-KPI Multivariate ({contam:.1%})", border=True, height="stretch")

st.space("small")

# Time Series Chart for Selected KPI with Expected Baseline & Highlighted Anomalies
with st.container(border=True):
    kpi_label = MONITORED_KPIS[kpi_inspect]["label"]
    st.markdown(f"**{kpi_label} — Daily actual vs. 14-day rolling baseline**")
    st.caption("Hover points to inspect Z-score deviations and multivariate Isolation Forest flags.")

    plot_df = ts_df[["date_str", kpi_inspect, f"{kpi_inspect}_expected"]].rename(
        columns={kpi_inspect: "actual", f"{kpi_inspect}_expected": "expected"}
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "dataset": {"source": plot_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            "series": [
                {
                    "type": "line",
                    "name": f"Actual {kpi_label}",
                    "showSymbol": False,
                    "encode": {"x": "date_str", "y": "actual"},
                    "lineStyle": {"width": 2, "color": "#38BDF8"},
                },
                {
                    "type": "line",
                    "name": "Rolling Expected",
                    "showSymbol": False,
                    "encode": {"x": "date_str", "y": "expected"},
                    "lineStyle": {"width": 2, "type": "dashed", "color": "#A78BFA"},
                },
            ],
        },
        height=330,
        alt=f"Daily {kpi_label} actual values compared against rolling expected baseline",
        key="anom_ts_chart",
    )

st.space("small")

# Anomaly Log Table with Filter
with st.container(border=True):
    st.markdown("**Detected anomaly register & explainable root-cause narratives**")
    st.caption("Rule-based diagnostic engine correlates multi-KPI telemetry to surface probable drivers and actions.")
    if anom_df.empty:
        render_empty_state("No anomalies detected", "Lower the Z-score threshold or raise Isolation Forest contamination to inspect milder shifts.")
    else:
        f_col1, f_col2 = st.columns(2)
        sev_pick = f_col1.multiselect("Filter Severity", ["Critical", "High", "Medium"], default=["Critical", "High", "Medium"], key="anom_sev_ms")
        det_pick = f_col2.multiselect("Filter Detector", ["Rolling Z-Score", "Isolation Forest"], default=["Rolling Z-Score", "Isolation Forest"], key="anom_det_ms")

        view_anom = anom_df[anom_df["Severity"].isin(sev_pick) & anom_df["Detector"].isin(det_pick)]
        display_cols = [
            "Anomaly Date",
            "KPI Affected",
            "Detector",
            "Severity",
            "Actual Value",
            "Expected Value",
            "Score",
            "Possible Contributing Factors",
            "Recommended Action",
        ]
        st.dataframe(view_anom[display_cols], hide_index=True, width="stretch", height=370, alt="Detected business KPI anomalies with severity, expected vs actual values, and recommended actions")
        st.download_button(
            "Download Anomaly Report (CSV)",
            data=view_anom[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="vantagebi_anomalies.csv",
            mime="text/csv",
            icon=":material/download:",
        )
