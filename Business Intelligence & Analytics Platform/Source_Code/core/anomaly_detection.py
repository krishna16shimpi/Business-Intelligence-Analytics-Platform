"""Anomaly Detection Engine: Rolling Z-Score & Isolation Forest Multivariate Detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from core.config import RANDOM_SEED
from core.database import query_df

MONITORED_KPIS: dict[str, dict[str, str]] = {
    "revenue": {"label": "Revenue", "fmt": "currency"},
    "orders": {"label": "Orders", "fmt": "integer"},
    "net_profit": {"label": "Net Profit", "fmt": "currency"},
    "marketing_spend": {"label": "Marketing Spend", "fmt": "currency"},
    "conversion_rate": {"label": "Conversion Rate", "fmt": "percent"},
    "fulfillment_rate": {"label": "Fulfillment Rate", "fmt": "percent"},
    "inventory_turnover": {"label": "Inventory Turnover", "fmt": "decimal"},
}


def _build_anomaly_narrative(kpi: str, actual: float, expected: float, row: pd.Series) -> tuple[str, str]:
    direction = "surge" if actual > expected else "drop"
    pct_diff = ((actual - expected) / expected * 100.0) if abs(expected) > 1e-6 else 0.0

    if kpi == "Revenue":
        if direction == "surge":
            factors = (
                f"Revenue jumped {pct_diff:+.1f}% above rolling baseline alongside {int(row['orders'])} orders "
                f"(fulfillment {row['fulfillment_rate']*100:.1f}%), indicating concentrated enterprise deal closures or seasonal promo volume."
            )
            action = "Verify order margin integrity, lock fulfillment capacity, and replicate top-converting campaign creatives."
        else:
            factors = (
                f"Revenue contracted {pct_diff:+.1f}% vs. expected; order count fell to {int(row['orders'])} "
                f"while fulfillment rate registered {row['fulfillment_rate']*100:.1f}%."
            )
            action = "Audit regional payment gateways, check delayed fulfillment tickets, and alert Sales Operations."
    elif kpi == "Orders":
        factors = f"Order volume deviated {pct_diff:+.1f}% from the 14-day rolling trend (Revenue: ${row['revenue']:,.0f})."
        action = "Review inbound funnel conversion and enterprise pipeline scheduling for batch renewals."
    elif kpi == "Net Profit":
        factors = f"Net Profit shifted {pct_diff:+.1f}% relative to expected; check discount depth, COGS, or marketing spend (${row['marketing_spend']:,.0f})."
        action = "Inspect high-discount transactions and operating expense spikes in Finance Summary."
    elif kpi == "Marketing Spend":
        factors = (
            f"Daily Marketing Spend deviated {pct_diff:+.1f}% from baseline (${actual:,.0f} vs ${expected:,.0f}) "
            f"with conversion rate at {row['conversion_rate']*100:.2f}%."
        )
        action = "Inspect ad-platform pacing rules, CPC bid caps, and campaign budget caps immediately."
    elif kpi == "Conversion Rate":
        factors = f"Lead-to-order conversion shifted {pct_diff:+.1f}% relative to rolling norm."
        action = "Verify landing-page checkout telemetry, lead qualification scoring, and channel mix."
    elif kpi == "Fulfillment Rate":
        factors = (
            f"Fulfillment Rate dropped/shifted {pct_diff:+.1f}% (actual {actual*100:.1f}% vs expected {expected*100:.1f}%); "
            f"inventory turnover moved to {row['inventory_turnover']:.2f}."
        )
        action = "Trigger Operations SLA triage, rebalance regional warehouse inventory, and notify affected enterprise accounts."
    elif kpi == "Inventory Turnover":
        factors = f"Inventory turnover shifted {pct_diff:+.1f}% alongside fulfillment rate {row['fulfillment_rate']*100:.1f}%."
        action = "Audit regional stock replenishment lead times and safety-stock thresholds."
    else:
        factors = (
            f"Multivariate Isolation Forest flagged an unusual joint pattern across Revenue (${row['revenue']:,.0f}), "
            f"Orders ({int(row['orders'])}), Spend (${row['marketing_spend']:,.0f}), and Fulfillment ({row['fulfillment_rate']*100:.1f}%)."
        )
        action = "Conduct cross-functional review across Sales, Marketing, and Operations for this operating date."
    return factors, action


def _classify_severity(score_mag: float) -> str:
    if score_mag >= 4.0:
        return "Critical"
    if score_mag >= 3.0:
        return "High"
    return "Medium"


def detect_anomalies(
    z_threshold: float = 2.6,
    contamination: float = 0.025,
    rolling_window: int = 14,
) -> dict[str, Any]:
    """Run Rolling Z-Score and Isolation Forest anomaly detection across 7 core KPIs."""
    daily = query_df(
        """
        WITH s AS (
            SELECT
                CAST(date AS DATE) AS date,
                SUM(revenue) AS revenue,
                COUNT(DISTINCT order_id) AS orders
            FROM vw_sales_enriched
            GROUP BY CAST(date AS DATE)
        ),
        f AS (
            SELECT
                CAST(date AS DATE) AS date,
                SUM(net_profit) AS net_profit
            FROM vw_finance_summary
            GROUP BY CAST(date AS DATE)
        ),
        m AS (
            SELECT
                CAST(date AS DATE) AS date,
                SUM(spend) AS marketing_spend,
                SUM(conversions) / NULLIF(CAST(SUM(leads) AS DOUBLE), 0) AS conversion_rate
            FROM vw_marketing_performance
            GROUP BY CAST(date AS DATE)
        ),
        o AS (
            SELECT
                CAST(date AS DATE) AS date,
                SUM(orders_fulfilled) / NULLIF(CAST(SUM(orders_received) AS DOUBLE), 0) AS fulfillment_rate,
                AVG(inventory_turnover) AS inventory_turnover
            FROM vw_operations_health
            GROUP BY CAST(date AS DATE)
        )
        SELECT
            s.date,
            s.revenue,
            s.orders,
            COALESCE(f.net_profit, 0) AS net_profit,
            COALESCE(m.marketing_spend, 0) AS marketing_spend,
            COALESCE(m.conversion_rate, 0) AS conversion_rate,
            COALESCE(o.fulfillment_rate, 1.0) AS fulfillment_rate,
            COALESCE(o.inventory_turnover, 6.0) AS inventory_turnover
        FROM s
        LEFT JOIN f ON s.date = f.date
        LEFT JOIN m ON s.date = m.date
        LEFT JOIN o ON s.date = o.date
        ORDER BY s.date
        """
    )
    daily["date"] = pd.to_datetime(daily["date"])

    records: list[dict[str, Any]] = []

    # 1. Univariate Rolling Z-Score per KPI
    for col, meta in MONITORED_KPIS.items():
        series = daily[col].astype(float)
        roll_mean = series.rolling(window=rolling_window, min_periods=7).mean().shift(1)
        roll_std = series.rolling(window=rolling_window, min_periods=7).std().shift(1)
        z_scores = (series - roll_mean) / roll_std.replace(0, np.nan)
        daily[f"{col}_z"] = z_scores.fillna(0.0)
        daily[f"{col}_expected"] = roll_mean.fillna(series.median())

        flagged = daily[np.abs(daily[f"{col}_z"]) >= z_threshold]
        for _, row in flagged.iterrows():
            z_val = float(row[f"{col}_z"])
            actual = float(row[col])
            expected = float(row[f"{col}_expected"])
            factors, action = _build_anomaly_narrative(col_label := meta["label"], actual, expected, row)
            records.append(
                {
                    "Anomaly Date": row["date"].strftime("%Y-%m-%d"),
                    "KPI Affected": col_label,
                    "kpi_key": col,
                    "Detector": "Rolling Z-Score",
                    "Severity": _classify_severity(abs(z_val)),
                    "Actual Value": round(actual, 4 if meta["fmt"] == "percent" else 2),
                    "Expected Value": round(expected, 4 if meta["fmt"] == "percent" else 2),
                    "Score": round(z_val, 2),
                    "Possible Contributing Factors": factors,
                    "Recommended Action": action,
                }
            )

    # 2. Multivariate Isolation Forest across all 7 KPIs
    feature_cols = list(MONITORED_KPIS.keys())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(daily[feature_cols].fillna(0.0))

    iso = IsolationForest(
        n_estimators=180,
        contamination=float(contamination),
        random_state=RANDOM_SEED,
    )
    iso_labels = iso.fit_predict(X_scaled)
    iso_scores = -iso.score_samples(X_scaled)  # higher = more anomalous
    daily["iso_flag"] = iso_labels == -1
    daily["iso_score"] = np.round(iso_scores, 4)

    med_row = daily[feature_cols].median()
    for _, row in daily[daily["iso_flag"]].iterrows():
        # Find the KPI with largest relative z-deviation on this date
        best_col = max(feature_cols, key=lambda c: abs(float(row[f"{c}_z"])))
        best_label = MONITORED_KPIS[best_col]["label"]
        actual = float(row[best_col])
        expected = float(row.get(f"{best_col}_expected", med_row[best_col]))
        z_mag = abs(float(row[f"{best_col}_z"]))
        factors, action = _build_anomaly_narrative("Multivariate", actual, expected, row)
        records.append(
            {
                "Anomaly Date": row["date"].strftime("%Y-%m-%d"),
                "KPI Affected": f"Multivariate ({best_label} lead)",
                "kpi_key": best_col,
                "Detector": "Isolation Forest",
                "Severity": _classify_severity(max(2.8, z_mag)),
                "Actual Value": round(actual, 4 if MONITORED_KPIS[best_col]["fmt"] == "percent" else 2),
                "Expected Value": round(expected, 4 if MONITORED_KPIS[best_col]["fmt"] == "percent" else 2),
                "Score": round(float(row["iso_score"]), 3),
                "Possible Contributing Factors": factors,
                "Recommended Action": action,
            }
        )

    anomalies_df = pd.DataFrame(records)
    if not anomalies_df.empty:
        sev_order = {"Critical": 0, "High": 1, "Medium": 2}
        anomalies_df["sev_rank"] = anomalies_df["Severity"].map(sev_order)
        anomalies_df = (
            anomalies_df.sort_values(["Anomaly Date", "sev_rank"], ascending=[False, True])
            .drop(columns=["sev_rank"])
            .reset_index(drop=True)
        )

    return {
        "daily_timeseries": daily,
        "anomalies": anomalies_df,
        "total_anomalies": len(anomalies_df),
        "critical_count": int((anomalies_df["Severity"] == "Critical").sum()) if not anomalies_df.empty else 0,
        "z_count": int((anomalies_df["Detector"] == "Rolling Z-Score").sum()) if not anomalies_df.empty else 0,
        "iso_count": int((anomalies_df["Detector"] == "Isolation Forest").sum()) if not anomalies_df.empty else 0,
    }
