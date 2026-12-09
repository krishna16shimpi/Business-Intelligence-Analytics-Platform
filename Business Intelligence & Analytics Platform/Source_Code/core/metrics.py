"""Semantic Layer loader and dynamic DuckDB KPI query engine."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
import yaml

from core.config import DIMENSIONS_YAML_PATH, METRICS_YAML_PATH
from core.database import query_df


@lru_cache(maxsize=1)
def load_semantic_metrics() -> dict[str, dict[str, Any]]:
    with METRICS_YAML_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("metrics", {})


@lru_cache(maxsize=1)
def load_semantic_dimensions() -> dict[str, dict[str, Any]]:
    with DIMENSIONS_YAML_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("dimensions", {})


def format_metric_value(value: float | int | None, fmt: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    v = float(value)
    if fmt == "currency":
        if abs(v) >= 1_000_000:
            return f"${v / 1_000_000:,.2f}M"
        if abs(v) >= 1_000:
            return f"${v:,.0f}"
        return f"${v:,.2f}"
    if fmt == "percent":
        return f"{v * 100:.2f}%"
    if fmt == "integer":
        return f"{int(round(v)):,}"
    if fmt == "multiplier":
        return f"{v:.2f}x"
    if fmt == "hours":
        return f"{v:.1f} hrs"
    if fmt == "days":
        return f"{v:.1f} days"
    return f"{v:,.2f}"


def _build_where_clause(
    base_table: str,
    start_date: str | None = None,
    end_date: str | None = None,
    regions: list[str] | None = None,
    products: list[str] | None = None,
    channels: list[str] | None = None,
    segments: list[str] | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    has_date = base_table in {
        "vw_sales_enriched",
        "vw_marketing_performance",
        "vw_finance_summary",
        "vw_operations_health",
    }
    if has_date and start_date:
        clauses.append("date >= CAST(? AS DATE)")
        params.append(str(start_date))
    if has_date and end_date:
        clauses.append("date <= CAST(? AS DATE)")
        params.append(str(end_date))

    if regions:
        placeholders = ", ".join(["?"] * len(regions))
        clauses.append(f"region_name IN ({placeholders})")
        params.extend(regions)

    if products and base_table == "vw_sales_enriched":
        placeholders = ", ".join(["?"] * len(products))
        clauses.append(f"product_name IN ({placeholders})")
        params.extend(products)

    if channels and base_table in {"vw_sales_enriched", "vw_marketing_performance", "vw_customer_360"}:
        placeholders = ", ".join(["?"] * len(channels))
        clauses.append(f"channel_name IN ({placeholders})")
        params.extend(channels)

    if segments and base_table in {"vw_sales_enriched", "vw_customer_360"}:
        placeholders = ", ".join(["?"] * len(segments))
        clauses.append(f"segment IN ({placeholders})")
        params.extend(segments)

    if not clauses:
        return "", []
    return "WHERE " + " AND ".join(clauses), params


def build_semantic_sql(
    metric_keys: list[str],
    dimension_key: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    regions: list[str] | None = None,
    products: list[str] | None = None,
    channels: list[str] | None = None,
    segments: list[str] | None = None,
    sort_by: str | None = None,
    sort_desc: bool = True,
    limit: int = 500,
) -> tuple[str, list[Any], str]:
    """Generate validated DuckDB SQL from selected semantic layer metrics & dimension."""
    metrics = load_semantic_metrics()
    dims = load_semantic_dimensions()

    if not metric_keys:
        raise ValueError("At least one metric must be selected.")

    first_m = metrics.get(metric_keys[0])
    if not first_m:
        raise ValueError(f"Unknown metric: {metric_keys[0]}")
    base_table = first_m["base_table"]

    compatible_keys = [k for k in metric_keys if k in metrics and metrics[k]["base_table"] == base_table]
    if not compatible_keys:
        compatible_keys = [metric_keys[0]]

    select_parts: list[str] = []
    group_by_clause = ""
    dim_col = None

    if dimension_key and dimension_key in dims:
        if dimension_key in first_m.get("supported_dimensions", []):
            dim_col = dims[dimension_key]["column"]
            select_parts.append(f"{dim_col} AS {dimension_key}")
            group_by_clause = f"GROUP BY {dim_col}"

    for mk in compatible_keys:
        expr = metrics[mk]["expression"]
        select_parts.append(f"{expr} AS {mk}")

    where_sql, params = _build_where_clause(
        base_table,
        start_date=start_date,
        end_date=end_date,
        regions=regions,
        products=products,
        channels=channels,
        segments=segments,
    )

    order_col = sort_by if (sort_by in compatible_keys or sort_by == dimension_key) else (
        dimension_key if dimension_key in ("date", "month", "quarter", "year") else compatible_keys[0]
    )
    order_dir = "ASC" if (order_col == dimension_key and dimension_key in ("date", "month", "quarter", "year")) else ("DESC" if sort_desc else "ASC")
    order_sql = f"ORDER BY {order_col} {order_dir}" if order_col else ""
    limit_val = max(1, min(int(limit), 5000))

    sql = (
        f"SELECT\n  {', '.join(select_parts)}\n"
        f"FROM {base_table}\n"
        f"{where_sql}\n"
        f"{group_by_clause}\n"
        f"{order_sql}\n"
        f"LIMIT {limit_val}"
    ).strip()
    return sql, params, base_table


def evaluate_metric_scalar(
    metric_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    regions: list[str] | None = None,
    segments: list[str] | None = None,
) -> float:
    """Evaluate a single scalar metric from the semantic layer."""
    sql, params, _ = build_semantic_sql(
        [metric_key],
        dimension_key=None,
        start_date=start_date,
        end_date=end_date,
        regions=regions,
        segments=segments,
        limit=1,
    )
    df = query_df(sql, params)
    if df.empty:
        return 0.0
    val = df.iloc[0][metric_key]
    return 0.0 if pd.isna(val) else float(val)


def evaluate_executive_kpis(
    start_date: str | None = None,
    end_date: str | None = None,
    regions: list[str] | None = None,
    segments: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute core KPIs across sales, finance, marketing, operations, and customers."""
    metrics_def = load_semantic_metrics()
    keys_by_table: dict[str, list[str]] = {}
    target_keys = [
        "revenue",
        "total_orders",
        "average_order_value",
        "gross_margin",
        "net_profit",
        "ebitda",
        "cash_flow",
        "customer_acquisition_cost",
        "return_on_ad_spend",
        "conversion_rate",
        "churn_rate",
        "customer_lifetime_value",
        "fulfillment_rate",
        "delayed_order_rate",
    ]
    for k in target_keys:
        bt = metrics_def[k]["base_table"]
        keys_by_table.setdefault(bt, []).append(k)

    results: dict[str, dict[str, Any]] = {}
    for bt, mkeys in keys_by_table.items():
        sql, params, _ = build_semantic_sql(
            mkeys,
            dimension_key=None,
            start_date=start_date,
            end_date=end_date,
            regions=regions,
            segments=segments,
            limit=1,
        )
        df = query_df(sql, params)
        for mk in mkeys:
            raw = 0.0 if df.empty or pd.isna(df.iloc[0][mk]) else float(df.iloc[0][mk])
            meta = metrics_def[mk]
            results[mk] = {
                "value": raw,
                "formatted": format_metric_value(raw, meta["format"]),
                "display_name": meta["display_name"],
                "description": meta["description"],
                "format": meta["format"],
                "target_direction": meta["target_direction"],
                "certified": meta.get("certified", False),
                "expression": meta["expression"],
                "base_table": meta["base_table"],
            }
    return results


def get_filter_options() -> dict[str, list[str]]:
    """Fetch distinct dimension filter options from DuckDB."""
    regions = query_df("SELECT region_name FROM dim_region ORDER BY region_name")["region_name"].tolist()
    products = query_df("SELECT product_name FROM dim_product ORDER BY product_name")["product_name"].tolist()
    channels = query_df("SELECT channel_name FROM dim_channel ORDER BY channel_name")["channel_name"].tolist()
    segments = query_df("SELECT DISTINCT segment FROM dim_customer ORDER BY segment")["segment"].tolist()
    bounds = query_df("SELECT MIN(date) AS min_d, MAX(date) AS max_d FROM dim_date").iloc[0]
    return {
        "regions": regions,
        "products": products,
        "channels": channels,
        "segments": segments,
        "min_date": str(bounds["min_d"]),
        "max_date": str(bounds["max_d"]),
    }
