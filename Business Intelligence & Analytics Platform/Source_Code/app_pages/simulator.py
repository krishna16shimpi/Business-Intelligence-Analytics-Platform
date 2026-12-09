"""Page 10: What-If Simulator — Interactive Strategic Elasticity & Scenario Lab."""

from __future__ import annotations

import streamlit as st

from core.metrics import format_metric_value
from core.simulator_engine import get_baseline_snapshot, simulate_what_if

start_d = st.session_state.resolved_start_date
end_d = st.session_state.resolved_end_date
regions = st.session_state.global_regions

baseline = get_baseline_snapshot(start_date=start_d, end_date=end_d, regions=regions)

st.info(
    "Scenario Modeling Notice: Projections below use an analytical elasticity model calibrated on the selected historical baseline. "
    "Results represent hypothetical scenario estimates for planning sensitivity, not guaranteed financial outcomes.",
    icon=":material/science:",
)

col_sliders, col_results = st.columns([1.0, 1.55], gap="large")

with col_sliders:
    with st.container(border=True):
        st.markdown("**Strategic Decision Levers**")
        price_chg = st.slider("Product Price Change (%)", min_value=-20.0, max_value=25.0, value=0.0, step=0.5, key="sim_price")
        mkt_chg = st.slider("Marketing Budget Change (%)", min_value=-40.0, max_value=60.0, value=0.0, step=2.5, key="sim_mkt")
        hc_chg = st.slider("Headcount / CS Capacity Change (%)", min_value=-20.0, max_value=35.0, value=0.0, step=1.0, key="sim_hc")
        disc_chg = st.slider("Average Discount Adjustment (pp)", min_value=-6.0, max_value=10.0, value=0.0, step=0.5, key="sim_disc")

        if st.button("Reset to Historical Baseline", icon=":material/restart_alt:", width="stretch", key="sim_reset_btn"):
            st.session_state.sim_price = 0.0
            st.session_state.sim_mkt = 0.0
            st.session_state.sim_hc = 0.0
            st.session_state.sim_disc = 0.0
            st.rerun()

sim = simulate_what_if(
    baseline=baseline,
    price_change_pct=price_chg,
    marketing_change_pct=mkt_chg,
    headcount_change_pct=hc_chg,
    discount_change_pp=disc_chg,
)

with col_results:
    # Immediate KPI Cards
    with st.grid(3, row_height=128, gap="small"):
        st.metric(
            "Baseline Revenue",
            format_metric_value(baseline["revenue"], "currency"),
            "Historical Window",
            border=True,
            height="stretch",
        )
        st.metric(
            "Simulated Revenue",
            format_metric_value(sim["predicted_revenue"], "currency"),
            f"{sim['revenue_pct_change']:+.2f}% vs Baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "Simulated Net Profit",
            format_metric_value(sim["predicted_net_profit"], "currency"),
            f"{sim['profit_pct_change']:+.2f}% vs Baseline",
            border=True,
            height="stretch",
        )

    with st.grid(3, row_height=128, gap="small"):
        st.metric(
            "Simulated Gross Margin",
            f"{sim['predicted_gross_margin']*100:.2f}%",
            f"{(sim['predicted_gross_margin'] - baseline['gross_margin'])*100:+.2f} pp",
            border=True,
            height="stretch",
        )
        st.metric(
            "Estimated Churn Rate",
            f"{sim['predicted_churn_rate']*100:.2f}%",
            f"{sim['churn_delta_pp']:+.2f} pp impact",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        st.metric(
            "Demand Volume Index",
            f"{sim['volume_multiplier']:.3f}x",
            "Net Elasticity Multiplier",
            border=True,
            height="stretch",
        )

    st.space("small")

    with st.container(border=True):
        st.markdown("**Baseline vs. Simulated Financial Comparison**")
        comp_df = sim["comparison_df"]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "dataset": {"source": comp_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {"type": "bar", "name": "Baseline", "encode": {"x": "Metric", "y": "Baseline"}, "itemStyle": {"color": "#38BDF8"}},
                    {"type": "bar", "name": "Simulated", "encode": {"x": "Metric", "y": "Simulated"}, "itemStyle": {"color": "#7C3AED"}},
                ],
            },
            height=290,
            alt="Grouped bar chart comparing baseline versus simulated revenue, gross profit, opex, and net profit",
            key="sim_comp_chart",
        )

with st.container(border=True):
    st.markdown("**Documented Analytical Assumptions & Scenario Sensitivity Table**")
    c_tbl, c_doc = st.columns([1.1, 1.2], gap="medium")
    c_tbl.dataframe(sim["comparison_df"], hide_index=True, width="stretch", alt="What-If scenario financial delta table")
    c_doc.markdown(
        """
        - **Price Elasticity (`-0.65`)**: Every +10% unit price increase dampens unit demand by ~6.5% while increasing per-unit revenue realization.
        - **Marketing Diminishing Returns (`+0.28` damped)**: Incremental ad spend expands lead volume with realistic saturation curve damping.
        - **Discount Elasticity (`+0.90` vol / margin drag)**: Higher discounting stimulates short-term volume (+0.9% per +1pp) at the direct cost of net price realization.
        - **Headcount / CS Throughput**: Expanding capacity increases OPEX linearly (`headcount_cost`) while improving fulfillment throughput and slightly reducing churn.
        - **Churn Sensitivity**: Aggressive price hikes lift predicted churn (`+0.22pp` per `+1%` price), partially offset by CS headcount or retention discounts.
        """
    )
