"""Controlled Natural Language to SQL Engine and Strict Read-Only SQL Validator."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.config import (
    ALLOWED_WAREHOUSE_TABLES,
    FORBIDDEN_SQL_KEYWORDS,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from core.database import query_df
from core.logging_utils import log_audit, log_genai

try:
    from openai import OpenAI  # type: ignore

    OPENAI_SDK_AVAILABLE = True
except Exception:
    OPENAI_SDK_AVAILABLE = False


@dataclass
class SQLValidationResult:
    valid: bool
    reason: str
    sanitized_sql: str


def validate_read_only_sql(sql: str, max_limit: int = 500) -> SQLValidationResult:
    """Strictly validate that SQL is a single SELECT statement over whitelisted tables."""
    if not sql or not sql.strip():
        return SQLValidationResult(False, "Empty SQL query.", "")

    cleaned = sql.strip().rstrip(";").strip()

    # Block multiple statements and SQL comments
    if ";" in cleaned:
        return SQLValidationResult(False, "Multiple SQL statements are blocked for security.", "")
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        return SQLValidationResult(False, "SQL comments (-- or /* */) are not permitted.", "")

    upper = cleaned.upper()
    if not re.match(r"^(SELECT|WITH)\b", upper):
        return SQLValidationResult(False, "Only SELECT read-only queries are permitted.", "")

    # Block forbidden destructive / DDL / administrative keywords
    tokens = set(re.findall(r"\b[A-Z_]+\b", upper))
    blocked = tokens.intersection(FORBIDDEN_SQL_KEYWORDS)
    if blocked:
        return SQLValidationResult(
            False,
            f"Forbidden SQL operation(s) detected: {', '.join(sorted(blocked))}.",
            "",
        )

    # Extract CTE aliases so WITH ctes AS (...) don't fail table whitelist
    cte_names = set(re.findall(r"\bWITH\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\b", cleaned, flags=re.IGNORECASE))
    cte_names.update(re.findall(r",\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", cleaned, flags=re.IGNORECASE))
    cte_lower = {c.lower() for c in cte_names}

    # Verify all referenced FROM / JOIN tables are in the warehouse whitelist
    refs = re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", cleaned, flags=re.IGNORECASE)
    if not refs:
        return SQLValidationResult(False, "Query must reference a valid warehouse table or view.", "")

    for ref in refs:
        r_low = ref.lower()
        if r_low not in ALLOWED_WAREHOUSE_TABLES and r_low not in cte_lower:
            return SQLValidationResult(
                False,
                f"Table or view '{ref}' is not in the approved analytical warehouse whitelist.",
                "",
            )

    # Enforce LIMIT cap
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", cleaned, flags=re.IGNORECASE)
    if limit_match:
        cur_lim = int(limit_match.group(1))
        if cur_lim > max_limit:
            cleaned = re.sub(r"\bLIMIT\s+\d+\b", f"LIMIT {max_limit}", cleaned, flags=re.IGNORECASE)
    else:
        cleaned = f"{cleaned}\nLIMIT {max_limit}"

    return SQLValidationResult(True, "Validated SELECT query.", cleaned)


EXAMPLE_PROMPTS = [
    "Show me revenue by region",
    "Which product generated the highest profit?",
    "What is the monthly revenue trend?",
    "Which customers have the highest churn risk?",
    "Compare marketing expenditure across channels",
    "Which region has the highest sales growth?",
    "Show top 10 enterprise customers by lifetime value",
    "How is fulfillment rate and delayed orders by region?",
]


def _rule_based_nl_to_sql(question: str) -> tuple[str, str, str]:
    """Deterministic semantic rule engine mapping natural language business questions to DuckDB SQL."""
    q = question.lower().strip()

    # Guard against explicit destructive phrasing
    if any(w in q for w in ("drop table", "delete from", "truncate", "insert into", "update fact_", "alter table")):
        return (
            "",
            "Blocked",
            "Destructive data manipulation commands are prohibited. Only read-only analytical queries are supported.",
        )

    # 1. Revenue / Sales Growth by Region
    if "growth" in q and ("region" in q or "sales" in q):
        return (
            """SELECT
  region_name AS Region,
  ROUND(SUM(CASE WHEN year = 2024 THEN revenue ELSE 0 END), 2) AS Revenue_2024,
  ROUND(SUM(CASE WHEN year = 2025 THEN revenue ELSE 0 END), 2) AS Revenue_2025,
  ROUND(
    (SUM(CASE WHEN year = 2025 THEN revenue ELSE 0 END) - SUM(CASE WHEN year = 2024 THEN revenue ELSE 0 END))
    / NULLIF(SUM(CASE WHEN year = 2024 THEN revenue ELSE 0 END), 0) * 100.0,
    2
  ) AS YoY_Growth_Pct
FROM vw_sales_enriched
GROUP BY region_name
ORDER BY YoY_Growth_Pct DESC
LIMIT 20""",
            "bar",
            "Compares 2024 vs. 2025 recognized revenue and YoY percentage growth across all geographic regions.",
        )

    # 2. Revenue by Region
    if ("revenue" in q or "sales" in q) and "region" in q:
        return (
            """SELECT
  region_name AS Region,
  COUNT(DISTINCT order_id) AS Total_Orders,
  ROUND(SUM(revenue), 2) AS Revenue,
  ROUND(SUM(gross_profit), 2) AS Gross_Profit,
  ROUND(SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100.0, 2) AS Margin_Pct
FROM vw_sales_enriched
GROUP BY region_name
ORDER BY Revenue DESC
LIMIT 20""",
            "bar",
            "Aggregates recognized revenue, order volume, gross profit, and gross margin by geographic region.",
        )

    # 3. Product Profit / Top Products
    if "product" in q and ("profit" in q or "highest" in q or "top" in q or "revenue" in q):
        return (
            """SELECT
  product_name AS Product,
  category AS Category,
  SUM(units) AS Units_Sold,
  ROUND(SUM(revenue), 2) AS Revenue,
  ROUND(SUM(gross_profit), 2) AS Gross_Profit,
  ROUND(SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100.0, 2) AS Gross_Margin_Pct
FROM vw_sales_enriched
GROUP BY product_name, category
ORDER BY Gross_Profit DESC
LIMIT 15""",
            "bar",
            "Ranks products by cumulative gross profit and displays revenue, units sold, and margin percentage.",
        )

    # 4. Monthly Revenue / Profit / Trend
    if ("monthly" in q or "trend" in q or "over time" in q) and ("revenue" in q or "sales" in q or "profit" in q):
        return (
            """SELECT
  year_month AS Month,
  COUNT(DISTINCT order_id) AS Orders,
  ROUND(SUM(revenue), 2) AS Revenue,
  ROUND(SUM(gross_profit), 2) AS Gross_Profit
FROM vw_sales_enriched
GROUP BY year_month
ORDER BY year_month ASC
LIMIT 36""",
            "line",
            "Tracks the 24-month trajectory of recognized monthly revenue, gross profit, and order volume.",
        )

    # 5. Churn Risk / Customers
    if "churn" in q or "at risk" in q or "retention" in q:
        return (
            """SELECT
  customer_id AS Customer_ID,
  customer_name AS Customer,
  segment AS Segment,
  region_name AS Region,
  recency_days AS Recency_Days,
  support_tickets AS Support_Tickets,
  nps_score AS NPS,
  ROUND(ltv, 2) AS LTV,
  churn_flag AS Churned_Flag
FROM vw_customer_360
ORDER BY (recency_days * 0.4 + support_tickets * 18 - nps_score * 8) DESC
LIMIT 25""",
            "table",
            "Surfaces high-risk customer accounts ranked by recency gap, support ticket load, and low NPS.",
        )

    # 6. Marketing Spend / Channels / ROAS
    if "marketing" in q or "spend" in q or "expenditure" in q or "roas" in q or "channel" in q:
        return (
            """SELECT
  channel_name AS Channel,
  ROUND(SUM(spend), 2) AS Marketing_Spend,
  SUM(impressions) AS Impressions,
  SUM(clicks) AS Clicks,
  SUM(leads) AS Leads,
  SUM(conversions) AS Conversions,
  ROUND(SUM(attributed_revenue) / NULLIF(SUM(spend), 0), 2) AS ROAS,
  ROUND(SUM(spend) / NULLIF(SUM(conversions), 0), 2) AS CAC
FROM vw_marketing_performance
GROUP BY channel_name
ORDER BY Marketing_Spend DESC
LIMIT 20""",
            "bar",
            "Compares marketing expenditure, funnel conversions, ROAS, and CAC across acquisition channels.",
        )

    # 7. Lifetime Value / Top Customers
    if "ltv" in q or "lifetime value" in q or ("top" in q and "customer" in q):
        return (
            """SELECT
  customer_id AS Customer_ID,
  customer_name AS Customer,
  segment AS Segment,
  region_name AS Region,
  total_orders AS Orders,
  ROUND(total_revenue, 2) AS Total_Revenue,
  ROUND(ltv, 2) AS LTV
FROM vw_customer_360
ORDER BY ltv DESC
LIMIT 15""",
            "bar",
            "Lists top customer accounts ranked by Customer Lifetime Value (LTV).",
        )

    # 8. Operations / Fulfillment / Delay / Inventory
    if "fulfill" in q or "delay" in q or "inventory" in q or "operation" in q or "sla" in q:
        return (
            """SELECT
  region_name AS Region,
  SUM(orders_received) AS Orders_Received,
  SUM(orders_fulfilled) AS Orders_Fulfilled,
  SUM(delayed_orders) AS Delayed_Orders,
  ROUND(SUM(orders_fulfilled) / NULLIF(CAST(SUM(orders_received) AS DOUBLE), 0) * 100.0, 2) AS Fulfillment_Rate_Pct,
  ROUND(AVG(avg_fulfillment_hours), 2) AS Avg_Fulfillment_Hours,
  ROUND(AVG(inventory_turnover), 2) AS Inventory_Turnover
FROM vw_operations_health
GROUP BY region_name
ORDER BY Fulfillment_Rate_Pct ASC
LIMIT 20""",
            "bar",
            "Evaluates operational fulfillment rate, delayed orders, cycle time, and inventory turnover by region.",
        )

    # 9. Finance / EBITDA / Cash Flow / Net Profit / Opex
    if "ebitda" in q or "cash flow" in q or "finance" in q or "opex" in q or "expense" in q or "profit" in q:
        return (
            """SELECT
  year_month AS Month,
  ROUND(SUM(revenue), 2) AS Revenue,
  ROUND(SUM(gross_profit), 2) AS Gross_Profit,
  ROUND(SUM(operating_expenses), 2) AS Operating_Expenses,
  ROUND(SUM(ebitda), 2) AS EBITDA,
  ROUND(SUM(net_profit), 2) AS Net_Profit,
  ROUND(SUM(cash_flow), 2) AS Cash_Flow
FROM vw_finance_summary
GROUP BY year_month
ORDER BY year_month ASC
LIMIT 36""",
            "line",
            "Summarizes monthly P&L performance including revenue, operating expenses, EBITDA, net profit, and cash flow.",
        )

    # 10. Segment Breakdown
    if "segment" in q or "tier" in q:
        return (
            """SELECT
  segment AS Segment,
  COUNT(DISTINCT customer_id) AS Customers,
  ROUND(AVG(ltv), 2) AS Avg_LTV,
  ROUND(SUM(total_revenue), 2) AS Total_Revenue,
  ROUND(AVG(CAST(churn_flag AS DOUBLE)) * 100.0, 2) AS Churn_Rate_Pct
FROM vw_customer_360
GROUP BY segment
ORDER BY Total_Revenue DESC
LIMIT 20""",
            "bar",
            "Breaks down customer count, average LTV, total revenue, and churn rate across commercial segments.",
        )

    return (
        "",
        "Unsupported",
        (
            "Query intent could not be mapped confidently to a validated analytical template. "
            "Try asking about revenue by region, top products by profit, monthly revenue trend, churn risk, "
            "marketing spend by channel, fulfillment rate, or EBITDA/cash flow."
        ),
    )


def run_nl_query(question: str, username: str = "analyst_demo", role: str = "Analyst") -> dict[str, Any]:
    """Translate a natural language question into validated DuckDB SQL and execute safely."""
    t0 = time.perf_counter()
    engine_label = "Local Rule-Based NLQ Engine"
    model_used = "semantic-rule-v1"
    sql = ""
    chart_hint = "bar"
    explanation = ""

    # Optional external OpenAI NL-to-SQL when explicitly configured
    if OPENAI_API_KEY and OPENAI_SDK_AVAILABLE:
        try:
            client = OpenAI(api_key=OPENAI_API_KEY, timeout=12.0)
            schema_prompt = (
                "Convert the user's business question into a single DuckDB SELECT query.\n"
                "Allowed views ONLY: vw_sales_enriched(order_id,date,year,year_month,region_name,product_name,category,channel_name,segment,units,revenue,cogs,gross_profit), "
                "vw_marketing_performance(date,year_month,channel_name,region_name,spend,impressions,clicks,leads,conversions,attributed_revenue), "
                "vw_finance_summary(date,year_month,region_name,revenue,gross_profit,operating_expenses,ebitda,net_profit,cash_flow,accounts_receivable), "
                "vw_operations_health(date,year_month,region_name,orders_received,orders_fulfilled,delayed_orders,avg_fulfillment_hours,inventory_turnover), "
                "vw_customer_360(customer_id,customer_name,segment,region_name,channel_name,recency_days,total_orders,total_revenue,ltv,aov,support_tickets,nps_score,churn_flag).\n"
                "Return strict JSON: {\"sql\": \"...\", \"chart\": \"bar|line|table\", \"explanation\": \"...\"}. SELECT only, LIMIT <= 100."
            )
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": schema_prompt},
                    {"role": "user", "content": question},
                ],
            )
            raw = resp.choices[0].message.content or ""
            parsed = json.loads(raw)
            sql = str(parsed.get("sql", "")).strip()
            chart_hint = str(parsed.get("chart", "bar"))
            explanation = str(parsed.get("explanation", "Generated by OpenAI."))
            engine_label = f"External LLM ({OPENAI_MODEL})"
            model_used = OPENAI_MODEL
        except Exception:
            sql = ""

    if not sql:
        sql, chart_hint, explanation = _rule_based_nl_to_sql(question)

    if not sql:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        log_audit(username, role, "NLQ_QUERY", "Natural Language Analytics", "REJECTED", explanation)
        return {
            "success": False,
            "engine": engine_label,
            "sql": "",
            "chart_hint": chart_hint,
            "explanation": explanation,
            "data": pd.DataFrame(),
            "error": explanation,
        }

    val = validate_read_only_sql(sql, max_limit=500)
    if not val.valid:
        log_audit(username, role, "SQL_SECURITY_BLOCK", "Natural Language Analytics", "BLOCKED", val.reason)
        return {
            "success": False,
            "engine": engine_label,
            "sql": sql,
            "chart_hint": "table",
            "explanation": val.reason,
            "data": pd.DataFrame(),
            "error": val.reason,
        }

    try:
        df = query_df(val.sanitized_sql)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        log_audit(username, role, "NLQ_QUERY", "Natural Language Analytics", "SUCCESS", f"rows={len(df)}")
        log_genai(username, engine_label, model_used, question, f"Returned {len(df)} rows: {explanation}", latency_ms)
        return {
            "success": True,
            "engine": engine_label,
            "sql": val.sanitized_sql,
            "chart_hint": chart_hint,
            "explanation": explanation,
            "data": df,
            "error": "",
        }
    except Exception as exc:
        log_audit(username, role, "NLQ_QUERY", "Natural Language Analytics", "ERROR", str(exc))
        return {
            "success": False,
            "engine": engine_label,
            "sql": val.sanitized_sql,
            "chart_hint": "table",
            "explanation": "SQL execution failed.",
            "data": pd.DataFrame(),
            "error": str(exc),
        }
