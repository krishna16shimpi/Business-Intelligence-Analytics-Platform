"""Centralized configuration and constants for VantageBI (AgentAI-044)."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

# Official Internship & Project Identity
PROJECT_NAME = "VantageBI — Business Intelligence & Analytics Platform"
SHORT_NAME = "VantageBI"
PROJECT_CODE = "AgentAI-044"
INTERNSHIP_ID = "7541"
STUDENT_NAME = "Krishna Shimpi"
STUDENT_ID = "DAS016271"
DOMAIN = "Enterprise Business Intelligence & Predictive Analytics"
VERSION = "1.0.0"

# Directory Topology
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample_data"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
SEMANTIC_DIR = BASE_DIR / "semantic_layer"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

for _d in (SAMPLE_DATA_DIR, WAREHOUSE_DIR, SEMANTIC_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DUCKDB_PATH = WAREHOUSE_DIR / "vantage_bi.duckdb"
METRICS_YAML_PATH = SEMANTIC_DIR / "metrics.yml"
DIMENSIONS_YAML_PATH = SEMANTIC_DIR / "dimensions.yml"
SAVED_REPORTS_PATH = DATA_DIR / "saved_reports.json"

# Reproducibility & Data Provenance
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
SYNTHETIC_LABEL = "Synthetic 24-Month Dataset (Seed=42)"

# Optional External AI (Strictly local fallback when unset)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

# SQL Security Guardrails
ALLOWED_WAREHOUSE_TABLES = {
    "fact_sales",
    "fact_marketing",
    "fact_finance",
    "fact_operations",
    "fact_customers",
    "dim_date",
    "dim_product",
    "dim_customer",
    "dim_region",
    "dim_channel",
    "vw_sales_enriched",
    "vw_marketing_performance",
    "vw_finance_summary",
    "vw_operations_health",
    "vw_customer_360",
}

FORBIDDEN_SQL_KEYWORDS = {
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "COPY",
    "EXPORT",
    "IMPORT",
    "PRAGMA",
    "CALL",
    "EXEC",
    "EXECUTE",
    "GRANT",
    "REVOKE",
    "MERGE",
    "VACUUM",
}

# Log Files
AUDIT_LOG_PATH = LOGS_DIR / "audit_log.csv"
GENAI_LOG_PATH = LOGS_DIR / "genai_log.csv"
FORECAST_LOG_PATH = LOGS_DIR / "forecast_log.csv"
REFRESH_LOG_PATH = LOGS_DIR / "refresh_log.csv"

# RBAC Roles
ROLES = ["Executive", "Finance", "Marketing", "Sales", "Operations", "Analyst", "Admin"]
