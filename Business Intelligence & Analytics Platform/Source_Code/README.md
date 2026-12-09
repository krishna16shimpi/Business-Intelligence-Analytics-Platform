# VantageBI — Enterprise Business Intelligence & Analytics Platform

**Project Code:** `AgentAI-044` | **Internship ID:** `7541`  
**Student:** Krishna Shimpi (`DAS016271`) | **Domain:** Enterprise Business Intelligence & Predictive Analytics

VantageBI is an end-to-end, local-first enterprise Business Intelligence SaaS platform built with **Python**, **Streamlit**, **DuckDB**, **Pandas**, **NumPy**, **Scikit-learn**, **XGBoost**, **SHAP**, **Plotly**, **Apache ECharts**, and **ReportLab**.

---

## Core Features

1. **Executive Overview**: Certified KPI bento cards with sparklines, ECharts revenue & margin trajectories, regional donut mix, channel ROAS comparisons, and AI executive intelligence briefs.
2. **KPI Deep Dive**: YAML-governed semantic layer with **33 business metrics** across Sales, Finance, Marketing, Operations, and Customer Intelligence, complete with dimensional breakdowns and slide-over formula drawers.
3. **Self-Service Data Explorer**: No-code query builder generating parameterized DuckDB SQL with multi-dimension filters, chart switching, CSV downloads, and saved report templates.
4. **Customer Segmentation**: Log-RFM (`Recency`, `Frequency`, `Monetary`) feature scaling + KMeans (`k=6`) clustering into *Champions, Loyal Customers, Potential Loyalists, New Customers, At Risk, Hibernating* with 3D visualization and marketing playbooks.
5. **Revenue & Demand Forecasts**: 6-month seasonal forecasting with weekly + yearly seasonality, 80%/95% confidence bands, and 90-day holdout MAPE/RMSE/MAE evaluation (uses `Prophet` when installed, with a built-in Fourier-Ridge Seasonal ML fallback).
6. **Customer Churn Intelligence**: Multi-model churn classification benchmark (`Logistic Regression`, `Random Forest`, `Gradient Boosting`, `XGBoost`), purchase propensity scoring, LTV regression (`MAE`, `RMSE`, `R²`), and real `SHAP TreeExplainer` global & per-customer top-5 feature attributions.
7. **Anomaly Detection**: Dual-engine monitoring combining **14-day Rolling Z-Score** and **7-KPI Multivariate Isolation Forest** with explainable root-cause narratives and recommended actions.
8. **Natural Language Analytics**: Chat-style NL-to-SQL interface protected by a strict **SELECT-only SQL Validator** (whitelisted views, single-statement enforcement, keyword blocking, 500-row cap) with local rule-based fallback and optional OpenAI support.
9. **What-If Simulator**: Real-time interactive elasticity simulator for product pricing, marketing budget, headcount capacity, and discount adjustments.
10. **Reports & Exports**: Board-style ReportLab PDF executive digests and filtered CSV exports.
11. **Admin & Settings**: DuckDB star-schema inventory, CSV integrity validation, 7-role RBAC matrix, Live Simulator data refresh, and Audit/GenAI/Forecast/Refresh telemetry logs.

---

## Technology Stack

- **Frontend & Visualization**: Streamlit (`st.navigation`, `st.grid`, `st.echarts_chart`, `st.dialog`), Plotly, Apache ECharts
- **Analytical Warehouse**: DuckDB (local columnar star schema + analytical views)
- **Semantic Layer**: PyYAML (`semantic_layer/metrics.yml`, `semantic_layer/dimensions.yml`)
- **Machine Learning & Explainability**: Scikit-learn, XGBoost, SHAP, SciPy, Prophet (optional with Fourier-Ridge fallback)
- **Reporting & QA**: ReportLab, Matplotlib, Pillow, pytest

---

## Project Structure

```text
Source_Code/
├── app.py                      # Main Streamlit entrypoint, RBAC gate & global toolbar
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
├── .env.example                # Optional environment configuration
├── .gitignore                  # Git ignore rules
├── .streamlit/config.toml      # Obsidian-Violet dark SaaS theme
├── app_pages/                  # 11 modular Streamlit pages
├── core/                       # Data, DuckDB, Semantic Layer, ML, SHAP, NLQ, RBAC, Logs
├── data/sample_data/           # 10 synthetic 24-month star-schema CSV files
├── semantic_layer/             # metrics.yml (33 KPIs) & dimensions.yml
├── reports/                    # Board PDF generator
├── utils/                      # Caching & UI styling helpers
└── tests/                      # Automated pytest suite
```

---

## Installation & Running Locally

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Optional: copy .env.example to .env if configuring an OpenAI API key
# Without an API key, all NLQ & insight features run locally via rule-based engines.

# 3. Launch the platform
streamlit run app.py
```

---

## Star Schema & Synthetic Datasets (`Seed = 42`)

All baseline CSVs cover **24 months (`2024-01-01` to `2025-12-31`)** and are transparently labelled as synthetic:

- **Dimension Tables**: `dim_date.csv`, `dim_product.csv`, `dim_customer.csv`, `dim_region.csv`, `dim_channel.csv`
- **Fact Tables**: `fact_sales.csv`, `fact_marketing.csv`, `fact_finance.csv`, `fact_operations.csv`, `fact_customers.csv`
- **Analytical Views in DuckDB**: `vw_sales_enriched`, `vw_marketing_performance`, `vw_finance_summary`, `vw_operations_health`, `vw_customer_360`

---

## Demo RBAC Roles

*(Local demonstration authentication for evaluation; default demo password: `DemoUser@2026`)*

| Role | Demo Username | Access Scope |
|---|---|---|
| Executive | `exec_demo` | Strategic KPIs, Forecasts, Churn, Anomalies, NLQ, Simulator, Reports |
| Finance | `fin_demo` | P&L, EBITDA, Cash Flow, Forecasts, Explorer, Simulator, Reports |
| Marketing | `mkt_demo` | Marketing Funnel, RFM Segmentation, Churn, Explorer, NLQ, Reports |
| Sales | `sales_demo` | Revenue, Segmentation, Forecasts, Churn, Simulator, NLQ |
| Operations | `ops_demo` | Fulfillment, Delays, Inventory, Anomalies, Explorer, Reports |
| Analyst | `analyst_demo` | Full analytics, SQL Explorer, ML & Simulator (no Admin logs) |
| Admin | `admin_demo` | Complete platform governance, warehouse refresh, and audit logs |

---

## Troubleshooting

- **Missing optional packages (`prophet`, `openai`)**: The application automatically activates its local `Fourier-Ridge Seasonal ML Forecaster` and `Local Rule-Based NLQ / Narrative Engine` without crashing.
- **Database lock or corrupted state**: Click **Refresh Data (Live Sim)** in the sidebar or Admin panel to rebuild `data/warehouse/vantage_bi.duckdb`.
