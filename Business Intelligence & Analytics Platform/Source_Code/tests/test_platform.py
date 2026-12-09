"""Automated verification suite for VantageBI (AgentAI-044)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.anomaly_detection import detect_anomalies
from core.authentication import authenticate_demo_user, get_allowed_pages, has_permission
from core.data_loader import ensure_sample_data_exists, validate_datasets
from core.database import get_warehouse_inventory, initialize_warehouse, query_df
from core.explainability import compute_churn_explanations, get_customer_top_factors
from core.forecasting import run_forecast
from core.insights import generate_executive_insights
from core.metrics import evaluate_executive_kpis, load_semantic_metrics
from core.prediction import train_and_score_customer_models
from core.query_engine import run_nl_query, validate_read_only_sql
from core.segmentation import run_rfm_segmentation
from core.simulator_engine import get_baseline_snapshot, simulate_what_if
from reports.board_report import build_executive_board_pdf


def test_data_and_warehouse_integrity():
    ensure_sample_data_exists()
    val = validate_datasets()
    assert val.valid, f"Dataset validation errors: {val.errors}"
    assert len(val.row_counts) == 10

    initialize_warehouse(force_rebuild=False)
    inv = get_warehouse_inventory()
    names = set(inv["Object Name"].tolist())
    assert {"fact_sales", "fact_customers", "vw_sales_enriched", "vw_customer_360"}.issubset(names)


def test_semantic_layer_33_metrics():
    metrics = load_semantic_metrics()
    assert len(metrics) >= 33
    kpis = evaluate_executive_kpis("2024-01-01", "2025-12-31")
    assert kpis["revenue"]["value"] > 0
    assert 0.0 < kpis["gross_margin"]["value"] < 1.0


def test_forecasting_pipeline():
    fc = run_forecast(target="revenue", horizon_months=6, prefer_prophet=True)
    assert fc["metrics"]["mape_pct"] < 35.0
    assert fc["forecast_total"] > 0
    assert len(fc["weekly_seasonality"]) == 7
    assert len(fc["yearly_seasonality"]) == 12


def test_ml_churn_ltv_propensity_and_shap():
    ml = train_and_score_customer_models()
    comp = ml["churn_comparison"]
    assert not comp.empty
    assert comp["ROC-AUC"].max() >= 0.75
    assert ml["ltv_metrics"]["mae"] > 0

    scored = ml["scored_customers"]
    assert {"risk_score", "risk_category", "purchase_propensity", "predicted_ltv", "retention_action"}.issubset(scored.columns)

    exp = compute_churn_explanations(ml["churn_pipeline"], ml["X_all"], scored["customer_id"])
    assert not exp["global_importance"].empty
    top5 = get_customer_top_factors(exp, scored["customer_id"].iloc[0], ml["X_all"], top_k=5)
    assert len(top5) == 5


def test_rfm_segmentation():
    seg = run_rfm_segmentation(n_clusters=6)
    segs = set(seg["segment_summary"]["rfm_segment"].tolist())
    expected = {"Champions", "Loyal Customers", "Potential Loyalists", "New Customers", "At Risk", "Hibernating"}
    assert segs == expected
    assert seg["silhouette_score"] > 0.1


def test_anomaly_detection():
    res = detect_anomalies(z_threshold=2.5, contamination=0.025)
    assert res["total_anomalies"] >= 3
    assert not res["anomalies"].empty


def test_sql_security_guardrails_and_nlq():
    assert validate_read_only_sql("SELECT region_name, SUM(revenue) FROM vw_sales_enriched GROUP BY region_name").valid
    assert not validate_read_only_sql("DROP TABLE fact_sales").valid
    assert not validate_read_only_sql("DELETE FROM fact_sales WHERE 1=1").valid
    assert not validate_read_only_sql("SELECT * FROM fact_sales; DROP TABLE fact_sales").valid
    assert not validate_read_only_sql("SELECT * FROM unauthorized_table").valid

    res = run_nl_query("Show me revenue by region")
    assert res["success"]
    assert not res["data"].empty


def test_what_if_and_board_pdf_and_rbac():
    assert authenticate_demo_user("admin_demo", "DemoUser@2026") is not None
    assert authenticate_demo_user("admin_demo", "wrong") is None
    assert "Admin & Settings" not in get_allowed_pages("Sales")
    assert has_permission("Admin", "can_admin")

    base = get_baseline_snapshot("2024-01-01", "2025-12-31")
    sim = simulate_what_if(base, price_change_pct=5.0, marketing_change_pct=10.0, headcount_change_pct=5.0, discount_change_pp=-1.0)
    assert sim["predicted_revenue"] > 0

    kpis = evaluate_executive_kpis("2024-01-01", "2025-12-31")
    insights = generate_executive_insights(kpis, anomalies_count=5, critical_anomalies=2, high_risk_customers=100, forecast_6m_revenue=5_000_000.0)
    reg_df = query_df("SELECT region_name, COUNT(*) AS orders, SUM(revenue) AS revenue, SUM(gross_profit) AS gross_profit, 50.0 AS margin_pct FROM vw_sales_enriched GROUP BY region_name")
    seg = run_rfm_segmentation(6)
    pdf_bytes = build_executive_board_pdf(kpis, insights, reg_df, seg["segment_summary"])
    assert pdf_bytes[:4] == b"%PDF"
