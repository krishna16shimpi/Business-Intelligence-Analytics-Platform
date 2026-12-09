"""What-If Scenario Simulation Engine grounded in historical DuckDB elasticity baselines."""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.database import query_df


def get_baseline_snapshot(
    start_date: str | None = None,
    end_date: str | None = None,
    regions: list[str] | None = None,
) -> dict[str, float]:
    """Compute historical baseline metrics for What-If scenario comparison."""
    where_parts: list[str] = []
    params: list[Any] = []
    if start_date:
        where_parts.append("date >= CAST(? AS DATE)")
        params.append(str(start_date))
    if end_date:
        where_parts.append("date <= CAST(? AS DATE)")
        params.append(str(end_date))
    if regions:
        ph = ", ".join(["?"] * len(regions))
        where_parts.append(f"region_name IN ({ph})")
        params.extend(regions)

    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    fin = query_df(
        f"""
        SELECT
            SUM(revenue) AS revenue,
            SUM(cogs) AS cogs,
            SUM(gross_profit) AS gross_profit,
            SUM(operating_expenses) AS opex,
            SUM(headcount_cost) AS headcount_cost,
            SUM(net_profit) AS net_profit
        FROM vw_finance_summary
        {where_sql}
        """,
        params or None,
    ).iloc[0]

    mkt = query_df(
        f"""
        SELECT SUM(spend) AS mkt_spend
        FROM vw_marketing_performance
        {where_sql}
        """,
        params or None,
    ).iloc[0]

    sales_disc = query_df(
        f"""
        SELECT AVG(discount_pct) AS avg_discount
        FROM vw_sales_enriched
        {where_sql}
        """,
        params or None,
    ).iloc[0]

    cust = query_df("SELECT AVG(CAST(churn_flag AS DOUBLE)) AS churn_rate FROM vw_customer_360").iloc[0]

    rev = float(fin["revenue"] or 0.0)
    cogs = float(fin["cogs"] or 0.0)
    opex = float(fin["opex"] or 0.0)
    hc = float(fin["headcount_cost"] or 0.0)
    mkt_spend = float(mkt["mkt_spend"] or 0.0)
    avg_disc = float(sales_disc["avg_discount"] or 0.08)
    churn_rate = float(cust["churn_rate"] or 0.16)
    gross_profit = rev - cogs
    net_profit = float(fin["net_profit"] or (gross_profit - opex))

    return {
        "revenue": rev,
        "cogs": cogs,
        "gross_profit": gross_profit,
        "gross_margin": (gross_profit / rev) if rev > 0 else 0.0,
        "opex": opex,
        "headcount_cost": hc,
        "mkt_spend": mkt_spend,
        "net_profit": net_profit,
        "avg_discount": avg_disc,
        "churn_rate": churn_rate,
    }


def simulate_what_if(
    baseline: dict[str, float],
    price_change_pct: float = 0.0,
    marketing_change_pct: float = 0.0,
    headcount_change_pct: float = 0.0,
    discount_change_pp: float = 0.0,
) -> dict[str, Any]:
    """Run deterministic elasticity-based scenario simulation.

    Model assumptions (transparently documented in UI & report):
    - Price elasticity of demand: -0.65 (10% price increase reduces unit volume by ~6.5%).
    - Marketing spend elasticity (diminishing returns): +0.28 * log1p/linear damped lift.
    - Discount volume boost: +0.90% volume per +1pp discount, offset by direct margin compression.
    - Headcount capacity impact: +0.18% revenue throughput per +1% headcount (capped), with direct OPEX cost.
    - Churn sensitivity: +0.22pp churn per +1% price hike; -0.18pp churn per +10% CS/headcount investment;
      -0.15pp churn per +1pp retention discount.
    """
    p_frac = price_change_pct / 100.0
    m_frac = marketing_change_pct / 100.0
    h_frac = headcount_change_pct / 100.0
    d_pp = discount_change_pp / 100.0  # e.g., +2pp => +0.02

    # Volume multiplier
    price_vol_effect = -0.65 * p_frac
    mkt_vol_effect = 0.28 * (m_frac / (1.0 + 0.5 * abs(m_frac)))
    disc_vol_effect = 0.90 * d_pp
    hc_vol_effect = 0.18 * max(-0.25, min(0.30, h_frac))

    volume_mult = max(0.45, 1.0 + price_vol_effect + mkt_vol_effect + disc_vol_effect + hc_vol_effect)

    # Effective net realization per unit after price & discount adjustments
    base_realization = max(0.5, 1.0 - baseline["avg_discount"])
    new_discount = max(0.0, min(0.40, baseline["avg_discount"] + d_pp))
    new_realization = (1.0 + p_frac) * (1.0 - new_discount)
    realization_mult = new_realization / base_realization

    pred_revenue = baseline["revenue"] * volume_mult * realization_mult
    pred_cogs = baseline["cogs"] * volume_mult
    pred_gross_profit = pred_revenue - pred_cogs
    pred_gross_margin = (pred_gross_profit / pred_revenue) if pred_revenue > 0 else 0.0

    # OPEX adjusts for marketing budget change + headcount cost change
    non_hc_opex = max(0.0, baseline["opex"] - baseline["headcount_cost"])
    pred_hc_cost = baseline["headcount_cost"] * (1.0 + h_frac)
    pred_mkt_delta = baseline["mkt_spend"] * m_frac
    pred_opex = non_hc_opex + pred_hc_cost + max(-baseline["mkt_spend"] * 0.5, pred_mkt_delta)

    pred_ebitda = pred_gross_profit - pred_opex
    pred_net_profit = pred_ebitda * 0.78

    # Estimated churn rate impact (clamped 2%..45%)
    churn_delta = (
        0.22 * p_frac
        - 0.018 * h_frac
        - 0.15 * d_pp
    )
    pred_churn = max(0.02, min(0.45, baseline["churn_rate"] + churn_delta))

    rev_pct_change = ((pred_revenue - baseline["revenue"]) / baseline["revenue"] * 100.0) if baseline["revenue"] > 0 else 0.0
    profit_pct_change = ((pred_net_profit - baseline["net_profit"]) / abs(baseline["net_profit"]) * 100.0) if abs(baseline["net_profit"]) > 1 else 0.0

    comparison_df = pd.DataFrame(
        [
            {
                "Metric": "Recognized Revenue",
                "Baseline": round(baseline["revenue"], 2),
                "Simulated": round(pred_revenue, 2),
                "Delta": round(pred_revenue - baseline["revenue"], 2),
            },
            {
                "Metric": "Gross Profit",
                "Baseline": round(baseline["gross_profit"], 2),
                "Simulated": round(pred_gross_profit, 2),
                "Delta": round(pred_gross_profit - baseline["gross_profit"], 2),
            },
            {
                "Metric": "Operating Expenses",
                "Baseline": round(baseline["opex"], 2),
                "Simulated": round(pred_opex, 2),
                "Delta": round(pred_opex - baseline["opex"], 2),
            },
            {
                "Metric": "Net Profit",
                "Baseline": round(baseline["net_profit"], 2),
                "Simulated": round(pred_net_profit, 2),
                "Delta": round(pred_net_profit - baseline["net_profit"], 2),
            },
        ]
    )

    return {
        "predicted_revenue": round(pred_revenue, 2),
        "revenue_pct_change": round(rev_pct_change, 2),
        "predicted_gross_profit": round(pred_gross_profit, 2),
        "predicted_gross_margin": round(pred_gross_margin, 4),
        "predicted_opex": round(pred_opex, 2),
        "predicted_net_profit": round(pred_net_profit, 2),
        "profit_pct_change": round(profit_pct_change, 2),
        "predicted_churn_rate": round(pred_churn, 4),
        "churn_delta_pp": round((pred_churn - baseline["churn_rate"]) * 100.0, 2),
        "volume_multiplier": round(volume_mult, 3),
        "comparison_df": comparison_df,
    }
