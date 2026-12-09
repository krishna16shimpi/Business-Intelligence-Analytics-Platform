"""Page 5: Revenue & Demand Forecasts — 6-Month Seasonal Predictive Engine."""

from __future__ import annotations

import streamlit as st

from core.metrics import format_metric_value
from utils.helpers import cached_filter_options, cached_forecast

buster = st.session_state.refresh_counter
opts = cached_filter_options(buster)

# Forecast Controls
with st.container(border=True):
    c1, c2, c3 = st.columns([1.1, 1.1, 1.0], gap="medium")
    target_choice = c1.segmented_control(
        "Forecast Target",
        options=["revenue", "units"],
        default="revenue",
        format_func=lambda x: "Recognized Revenue ($)" if x == "revenue" else "Unit Demand Volume",
        required=True,
        key="fc_target_seg",
    )
    region_choice = c2.selectbox(
        "Regional Scope",
        options=["All Regions"] + opts["regions"],
        key="fc_region_sel",
    )
    horizon_months = c3.slider("Forecast Horizon (Months)", min_value=3, max_value=9, value=6, key="fc_horizon_slider")

with st.skeleton(height=420):
    fc = cached_forecast(
        target=target_choice,
        horizon_months=horizon_months,
        region_filter=region_choice,
        prefer_prophet=True,
        cache_buster=buster,
    )

m = fc["metrics"]
fmt_type = "currency" if target_choice == "revenue" else "integer"

# Engine Provenance Notice
if fc["prophet_available"] and "Prophet" in fc["engine"]:
    st.badge(f"Active Engine: {fc['engine']}", icon=":material/verified:", color="green")
else:
    st.badge(f"Active Engine: {fc['engine']}", icon=":material/memory:", color="violet")
    if fc["fallback_note"]:
        st.caption(f"Note: {fc['fallback_note']}. Weekly & yearly Fourier seasonal decomposition + ridge trend active.")

# Evaluation & Projection KPI Cards
with st.grid(4, row_height=130, gap="medium"):
    st.metric(
        f"{horizon_months}-Month Projected Total",
        format_metric_value(fc["forecast_total"], fmt_type),
        f"80% CI: {format_metric_value(fc['forecast_lower_80'], fmt_type)} – {format_metric_value(fc['forecast_upper_80'], fmt_type)}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Holdout MAPE (60-Day Test)",
        f"{m['mape_pct']:.2f}%",
        "Daily Seasonal Evaluation",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Holdout RMSE",
        format_metric_value(m["rmse"], fmt_type),
        f"MAE: {format_metric_value(m['mae'], fmt_type)}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Explained Variance (R²)",
        f"{m['r2']:.3f}",
        f"Runtime: {fc['latency_ms']:.0f} ms",
        border=True,
        height="stretch",
    )

st.space("small")

# Fan Chart: Historical Actuals + Predicted + 80% Confidence Band
monthly_df = fc["monthly_df"].copy()
monthly_df["band_width_80"] = (monthly_df["upper_80"] - monthly_df["lower_80"]).clip(lower=0).round(2)

with st.container(border=True):
    st.markdown(f"**Historical actuals vs. {horizon_months}-month forecast with 80% confidence interval**")
    st.caption("Monthly aggregated trajectory across 24 historical months and forward projection horizon.")
    band_cfg = {
        "type": "line",
        "name": "80% CI Band",
        "stack": "ci80",
        "stackStrategy": "all",
        "showSymbol": False,
        "tooltip": {"show": False},
        "lineStyle": {"width": 0},
    }
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar" if target_choice == "revenue" else "compact"},
            "legend": {"top": 0},
            "dataset": {"source": monthly_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            "series": [
                {**band_cfg, "encode": {"x": "year_month", "y": "lower_80"}},
                {**band_cfg, "encode": {"x": "year_month", "y": "band_width_80"}, "areaStyle": {"opacity": 0.18, "color": "#7C3AED"}},
                {
                    "type": "line",
                    "name": "Actual",
                    "smooth": True,
                    "encode": {"x": "year_month", "y": "actual"},
                    "lineStyle": {"width": 3, "color": "#38BDF8"},
                    "itemStyle": {"color": "#38BDF8"},
                },
                {
                    "type": "line",
                    "name": "Predicted Forecast",
                    "smooth": True,
                    "encode": {"x": "year_month", "y": "predicted", "tooltip": ["upper_80", "predicted", "lower_80"]},
                    "lineStyle": {"width": 3, "type": "dashed", "color": "#A78BFA"},
                    "itemStyle": {"color": "#A78BFA"},
                },
            ],
        },
        height=370,
        alt="Monthly actual and 6-month predicted forecast with shaded 80 percent confidence band",
        key="fc_fan_chart",
    )

st.space("small")

# Weekly & Yearly Seasonality + Holdout Evaluation
c_w, c_y = st.columns(2, gap="medium")

with c_w:
    with st.container(border=True):
        st.markdown("**Weekly seasonality index**")
        st.caption("Relative day-of-week demand multiplier (1.00 = weekly average).")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": fc["weekly_seasonality"]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0.5},
                "series": [
                    {
                        "type": "bar",
                        "name": "Weekly Index",
                        "encode": {"x": "dow", "y": "seasonal_index"},
                        "itemStyle": {"color": "#38BDF8"},
                    }
                ],
            },
            height=270,
            alt="Day-of-week seasonality index showing higher weekday B2B activity",
            key="fc_weekly_chart",
        )

with c_y:
    with st.container(border=True):
        st.markdown("**Yearly seasonality profile**")
        st.caption("Monthly cyclicality across the annual enterprise budget calendar.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": fc["yearly_seasonality"]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0.6},
                "series": [
                    {
                        "type": "line",
                        "smooth": True,
                        "areaStyle": {"opacity": 0.2, "color": "#7C3AED"},
                        "name": "Yearly Index",
                        "encode": {"x": "month_name", "y": "seasonal_index"},
                        "itemStyle": {"color": "#7C3AED"},
                    }
                ],
            },
            height=270,
            alt="Yearly seasonality curve highlighting Q4 seasonal expansion",
            key="fc_yearly_chart",
        )

with st.container(border=True):
    st.markdown("**Monthly forecast table & export**")
    future_table = monthly_df[monthly_df["is_forecast"]][["year_month", "predicted", "lower_80", "upper_80", "lower_95", "upper_95"]].copy()
    st.dataframe(future_table, hide_index=True, width="stretch", alt="Monthly six-month forecast with 80 and 95 percent intervals")
    st.download_button(
        "Download Forecast Schedule (CSV)",
        data=monthly_df.to_csv(index=False).encode("utf-8"),
        file_name=f"vantagebi_forecast_{target_choice}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
