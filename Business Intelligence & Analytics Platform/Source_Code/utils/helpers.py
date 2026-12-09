"""Cached data loaders, ML runners, and saved-report persistence for VantageBI."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
import streamlit as st

from core.anomaly_detection import detect_anomalies
from core.config import SAVED_REPORTS_PATH
from core.database import initialize_warehouse, query_df, refresh_warehouse
from core.explainability import compute_churn_explanations
from core.forecasting import run_forecast
from core.logging_utils import log_audit, log_refresh
from core.metrics import evaluate_executive_kpis, get_filter_options
from core.prediction import train_and_score_customer_models
from core.segmentation import run_rfm_segmentation


@st.cache_resource(show_spinner="Initializing DuckDB Star Schema Warehouse...")
def ensure_warehouse_ready() -> bool:
    initialize_warehouse(force_rebuild=False)
    return True


@st.cache_data(ttl="10m", max_entries=10)
def cached_filter_options(cache_buster: int = 0) -> dict[str, Any]:
    _ = cache_buster
    return get_filter_options()


@st.cache_data(ttl="10m", max_entries=50)
def cached_executive_kpis(
    start_date: str,
    end_date: str,
    regions: tuple[str, ...],
    segments: tuple[str, ...],
    cache_buster: int = 0,
) -> dict[str, dict[str, Any]]:
    _ = cache_buster
    return evaluate_executive_kpis(
        start_date=start_date,
        end_date=end_date,
        regions=list(regions) if regions else None,
        segments=list(segments) if segments else None,
    )


@st.cache_data(ttl="15m", max_entries=20)
def cached_forecast(
    target: str = "revenue",
    horizon_months: int = 6,
    region_filter: str = "All Regions",
    prefer_prophet: bool = True,
    cache_buster: int = 0,
) -> dict[str, Any]:
    _ = cache_buster
    return run_forecast(
        target=target,
        horizon_months=horizon_months,
        region_filter=region_filter,
        prefer_prophet=prefer_prophet,
    )


@st.cache_resource(max_entries=4)
def cached_ml_bundle(cache_buster: int = 0) -> dict[str, Any]:
    _ = cache_buster
    ml_res = train_and_score_customer_models()
    explain_res = compute_churn_explanations(
        ml_res["churn_pipeline"],
        ml_res["X_all"],
        ml_res["scored_customers"]["customer_id"],
    )
    return {"ml": ml_res, "explain": explain_res}


@st.cache_data(ttl="15m", max_entries=10)
def cached_segmentation(n_clusters: int = 6, cache_buster: int = 0) -> dict[str, Any]:
    _ = cache_buster
    return run_rfm_segmentation(n_clusters=n_clusters)


@st.cache_data(ttl="10m", max_entries=20)
def cached_anomalies(
    z_threshold: float = 2.6,
    contamination: float = 0.025,
    cache_buster: int = 0,
) -> dict[str, Any]:
    _ = cache_buster
    return detect_anomalies(z_threshold=z_threshold, contamination=contamination)


def trigger_live_data_refresh(username: str, role: str) -> dict[str, Any]:
    """Run Live Simulator data refresh: regenerate records, rebuild DuckDB, re-score ML & anomalies."""
    t0 = time.perf_counter()
    step = int(st.session_state.get("refresh_counter", 0)) + 1
    st.session_state.refresh_counter = step

    summary = refresh_warehouse(seed_offset=step, extra_orders=35 + (step * 7) % 30)
    st.cache_data.clear()
    st.cache_resource.clear()

    # Re-warm core anomaly & ML scoring immediately so log reflects real numbers
    anom = cached_anomalies(cache_buster=step)
    cached_ml_bundle(cache_buster=step)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    log_refresh(
        triggered_by=f"{username} ({role})",
        rows_sales=summary["rows_sales"],
        rows_customers=summary["rows_customers"],
        anomalies_detected=anom["total_anomalies"],
        duration_ms=elapsed_ms,
        status="SUCCESS",
    )
    log_audit(username, role, "LIVE_DATA_REFRESH", "Live Simulator", "SUCCESS", f"seed={summary['seed']}")
    return {**summary, "anomalies_detected": anom["total_anomalies"], "duration_ms": round(elapsed_ms, 1)}


def load_saved_reports() -> list[dict[str, Any]]:
    if not SAVED_REPORTS_PATH.exists():
        return [
            {
                "name": "Regional Revenue & Margin QBR",
                "metrics": ["revenue", "gross_profit", "gross_margin"],
                "dimension": "region",
                "limit": 50,
            },
            {
                "name": "Channel Marketing ROAS & CAC",
                "metrics": ["return_on_ad_spend", "customer_acquisition_cost", "conversion_rate"],
                "dimension": "channel",
                "limit": 50,
            },
        ]
    try:
        return json.loads(SAVED_REPORTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_report_config(report: dict[str, Any]) -> None:
    existing = load_saved_reports()
    existing = [r for r in existing if r.get("name") != report.get("name")]
    existing.insert(0, report)
    SAVED_REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAVED_REPORTS_PATH.write_text(json.dumps(existing[:25], indent=2), encoding="utf-8")


def run_sql_safe(sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    return query_df(sql, params)
