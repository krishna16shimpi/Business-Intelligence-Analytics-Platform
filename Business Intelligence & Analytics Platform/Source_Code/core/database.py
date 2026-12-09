"""DuckDB Star Schema Analytical Warehouse, Views, and Query Execution Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from core.config import DUCKDB_PATH, RANDOM_SEED, SAMPLE_DATA_DIR
from core.data_loader import EXPECTED_FILES, ensure_sample_data_exists, generate_all_datasets


def _load_tables_into_conn(conn: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    for fname in EXPECTED_FILES:
        table_name = fname.replace(".csv", "")
        csv_path = (data_dir / fname).resolve().as_posix()
        conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_csv_auto('{csv_path}', header=true)")


def _create_analytical_views(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE OR REPLACE VIEW vw_sales_enriched AS
        SELECT
            s.order_id,
            s.date_key,
            CAST(d.date AS DATE) AS date,
            d.year,
            d.quarter,
            d.month,
            d.month_name,
            d.year_month,
            d.fiscal_quarter,
            d.day_of_week,
            d.is_weekend,
            s.customer_id,
            c.customer_name,
            c.segment,
            c.account_tier,
            s.product_id,
            p.product_name,
            p.category,
            p.sub_category,
            s.region_id,
            r.region_name,
            s.channel_id,
            ch.channel_name,
            ch.channel_type,
            s.units,
            s.unit_price,
            s.discount_pct,
            s.discount_amount,
            s.gross_revenue,
            s.revenue,
            s.cogs,
            s.gross_profit,
            s.order_status
        FROM fact_sales s
        JOIN dim_date d ON s.date_key = d.date_key
        JOIN dim_product p ON s.product_id = p.product_id
        JOIN dim_customer c ON s.customer_id = c.customer_id
        JOIN dim_region r ON s.region_id = r.region_id
        JOIN dim_channel ch ON s.channel_id = ch.channel_id;
        """
    )

    conn.execute(
        """
        CREATE OR REPLACE VIEW vw_marketing_performance AS
        SELECT
            m.campaign_id,
            m.date_key,
            CAST(d.date AS DATE) AS date,
            d.year,
            d.quarter,
            d.month,
            d.year_month,
            d.fiscal_quarter,
            m.channel_id,
            ch.channel_name,
            ch.channel_type,
            m.region_id,
            r.region_name,
            m.spend,
            m.impressions,
            m.clicks,
            m.leads,
            m.conversions,
            m.attributed_revenue
        FROM fact_marketing m
        JOIN dim_date d ON m.date_key = d.date_key
        JOIN dim_channel ch ON m.channel_id = ch.channel_id
        JOIN dim_region r ON m.region_id = r.region_id;
        """
    )

    conn.execute(
        """
        CREATE OR REPLACE VIEW vw_finance_summary AS
        SELECT
            f.finance_id,
            f.date_key,
            CAST(d.date AS DATE) AS date,
            d.year,
            d.quarter,
            d.month,
            d.year_month,
            d.fiscal_quarter,
            f.region_id,
            r.region_name,
            f.revenue,
            f.cogs,
            f.gross_profit,
            f.operating_expenses,
            f.headcount_cost,
            f.ebitda,
            f.net_profit,
            f.cash_flow,
            f.accounts_receivable
        FROM fact_finance f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_region r ON f.region_id = r.region_id;
        """
    )

    conn.execute(
        """
        CREATE OR REPLACE VIEW vw_operations_health AS
        SELECT
            o.ops_id,
            o.date_key,
            CAST(d.date AS DATE) AS date,
            d.year,
            d.quarter,
            d.month,
            d.year_month,
            d.fiscal_quarter,
            o.region_id,
            r.region_name,
            o.orders_received,
            o.orders_fulfilled,
            o.delayed_orders,
            o.avg_fulfillment_hours,
            o.inventory_units,
            o.inventory_turnover,
            o.sla_breaches
        FROM fact_operations o
        JOIN dim_date d ON o.date_key = d.date_key
        JOIN dim_region r ON o.region_id = r.region_id;
        """
    )

    conn.execute(
        """
        CREATE OR REPLACE VIEW vw_customer_360 AS
        SELECT
            fc.customer_id,
            dc.customer_name,
            fc.segment,
            dc.account_tier,
            dc.industry,
            dc.company_size,
            fc.region_id,
            r.region_name,
            dc.channel_id,
            ch.channel_name,
            CAST(fc.signup_date AS DATE) AS signup_date,
            CAST(fc.last_order_date AS DATE) AS last_order_date,
            fc.recency_days,
            fc.total_orders,
            fc.total_units,
            fc.total_revenue,
            fc.ltv,
            fc.aov,
            fc.purchase_frequency,
            fc.avg_discount_pct,
            fc.support_tickets,
            fc.nps_score,
            fc.days_since_last_login,
            fc.contract_months,
            fc.churn_flag,
            fc.repeat_purchase_flag
        FROM fact_customers fc
        JOIN dim_customer dc ON fc.customer_id = dc.customer_id
        JOIN dim_region r ON fc.region_id = r.region_id
        JOIN dim_channel ch ON dc.channel_id = ch.channel_id;
        """
    )


def initialize_warehouse(force_rebuild: bool = False) -> Path:
    """Ensure sample data and DuckDB star schema warehouse exist and are populated."""
    ensure_sample_data_exists()
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    needs_build = force_rebuild or not DUCKDB_PATH.exists()

    with duckdb.connect(str(DUCKDB_PATH)) as conn:
        if not needs_build:
            tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
            required = {f.replace(".csv", "") for f in EXPECTED_FILES}
            if not required.issubset(tables):
                needs_build = True
        if needs_build:
            _load_tables_into_conn(conn, SAMPLE_DATA_DIR)
            _create_analytical_views(conn)
    return DUCKDB_PATH


def refresh_warehouse(seed_offset: int = 1, extra_orders: int = 45) -> dict[str, Any]:
    """Generate fresh synthetic business records, rebuild DuckDB warehouse, and return summary."""
    new_seed = RANDOM_SEED + seed_offset
    datasets = generate_all_datasets(
        seed=new_seed,
        output_dir=SAMPLE_DATA_DIR,
        extra_orders=extra_orders,
        noise_scale=1.0 + (seed_offset % 5) * 0.015,
    )
    initialize_warehouse(force_rebuild=True)
    return {
        "seed": new_seed,
        "rows_sales": len(datasets["fact_sales"]),
        "rows_customers": len(datasets["fact_customers"]),
        "rows_marketing": len(datasets["fact_marketing"]),
    }


def query_df(sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    """Execute a read-only SQL query against the local DuckDB warehouse."""
    initialize_warehouse(force_rebuild=False)
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as conn:
        if params:
            return conn.execute(sql, params).df()
        return conn.execute(sql).df()


def get_warehouse_inventory() -> pd.DataFrame:
    """Return table/view inventory and row counts for Admin diagnostics."""
    initialize_warehouse(force_rebuild=False)
    rows = []
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as conn:
        objs = conn.execute(
            "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema='main' ORDER BY table_type, table_name"
        ).fetchall()
        for name, ttype in objs:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            rows.append({"Object Name": name, "Type": ttype, "Row Count": int(cnt)})
    return pd.DataFrame(rows)
