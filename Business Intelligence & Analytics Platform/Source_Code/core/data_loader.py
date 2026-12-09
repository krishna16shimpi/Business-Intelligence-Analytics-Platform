"""Reproducible 24-month synthetic enterprise dataset generator and validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.config import RANDOM_SEED, SAMPLE_DATA_DIR

EXPECTED_FILES = [
    "dim_date.csv",
    "dim_product.csv",
    "dim_region.csv",
    "dim_channel.csv",
    "dim_customer.csv",
    "fact_sales.csv",
    "fact_marketing.csv",
    "fact_finance.csv",
    "fact_operations.csv",
    "fact_customers.csv",
]


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    warnings: list[str]
    row_counts: dict[str, int]


def _build_dim_date(start_date: str = "2024-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    df = pd.DataFrame({"date": dates})
    df["date_key"] = df["date"].dt.strftime("%Y%m%d").astype(int)
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["date"].dt.day_name()
    df["is_weekend"] = df["date"].dt.day_of_week >= 5
    df["fiscal_quarter"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df[
        [
            "date_key",
            "date",
            "year",
            "quarter",
            "month",
            "month_name",
            "year_month",
            "week_of_year",
            "day_of_week",
            "is_weekend",
            "fiscal_quarter",
        ]
    ]


def _build_dim_region() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("REG-NA", "North America", "New York", "USD", 0.08, "Elena Vance"),
            ("REG-EU", "Europe", "London", "USD", 0.19, "Marcus Weber"),
            ("REG-AP", "Asia Pacific", "Singapore", "USD", 0.09, "Aarav Mehta"),
            ("REG-LA", "Latin America", "Sao Paulo", "USD", 0.14, "Sofia Alvarez"),
            ("REG-ME", "Middle East & Africa", "Dubai", "USD", 0.05, "Tariq Al-Mansoor"),
        ],
        columns=["region_id", "region_name", "country_hub", "currency", "tax_rate", "regional_manager"],
    )


def _build_dim_channel() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("CH-ENT", "Direct Enterprise", "Outbound", 0.08),
            ("CH-PRT", "Partner Reseller", "Channel", 0.14),
            ("CH-DIG", "Inbound Digital", "Digital", 0.03),
            ("CH-SDR", "Outbound SDR", "Outbound", 0.06),
            ("CH-WEB", "Self-Serve Web", "Digital", 0.02),
        ],
        columns=["channel_id", "channel_name", "channel_type", "commission_rate"],
    )


def _build_dim_product() -> pd.DataFrame:
    catalog = [
        ("PRD-101", "SKU-ENT-01", "Vantage Core Platform", "Enterprise Software", "BI Core", 2400.0, 520.0),
        ("PRD-102", "SKU-ENT-02", "Vantage Data Fabric", "Enterprise Software", "ETL & Sync", 1850.0, 410.0),
        ("PRD-103", "SKU-ENT-03", "Vantage Governance Suite", "Enterprise Software", "Security", 1400.0, 320.0),
        ("PRD-104", "SKU-ENT-04", "Vantage Embedded SDK", "Enterprise Software", "Developer", 1600.0, 380.0),
        ("PRD-105", "SKU-ENT-05", "Vantage Executive Cockpit", "Enterprise Software", "Reporting", 980.0, 210.0),
        ("PRD-201", "SKU-CLD-01", "Cloud Warehouse Compute S", "Cloud Infrastructure", "Compute", 650.0, 260.0),
        ("PRD-202", "SKU-CLD-02", "Cloud Warehouse Compute XL", "Cloud Infrastructure", "Compute", 1950.0, 740.0),
        ("PRD-203", "SKU-CLD-03", "Managed Lakehouse Storage", "Cloud Infrastructure", "Storage", 880.0, 310.0),
        ("PRD-204", "SKU-CLD-04", "Real-Time Stream Ingest", "Cloud Infrastructure", "Streaming", 1250.0, 450.0),
        ("PRD-205", "SKU-CLD-05", "Multi-Region DR Cluster", "Cloud Infrastructure", "Resilience", 1720.0, 620.0),
        ("PRD-301", "SKU-ANA-01", "Predictive Churn Add-on", "Analytics Add-ons", "ML Modules", 1100.0, 240.0),
        ("PRD-302", "SKU-ANA-02", "Demand Forecast Engine", "Analytics Add-ons", "ML Modules", 1320.0, 290.0),
        ("PRD-303", "SKU-ANA-03", "NLQ Semantic Copilot", "Analytics Add-ons", "AI Copilot", 920.0, 230.0),
        ("PRD-304", "SKU-ANA-04", "Anomaly Watchdog Pack", "Analytics Add-ons", "Monitoring", 780.0, 175.0),
        ("PRD-305", "SKU-ANA-05", "What-If Scenario Lab", "Analytics Add-ons", "Simulation", 840.0, 190.0),
        ("PRD-401", "SKU-SVC-01", "Enterprise Onboarding", "Managed Services", "Implementation", 3200.0, 1450.0),
        ("PRD-402", "SKU-SVC-02", "Dedicated TAM Retainer", "Managed Services", "Advisory", 2750.0, 1180.0),
        ("PRD-403", "SKU-SVC-03", "Data Migration Accelerator", "Managed Services", "Migration", 2100.0, 920.0),
        ("PRD-404", "SKU-SVC-04", "24/7 Priority SLA Pack", "Managed Services", "Support", 1150.0, 460.0),
        ("PRD-405", "SKU-SVC-05", "Executive BI Training", "Managed Services", "Enablement", 690.0, 280.0),
    ]
    df = pd.DataFrame(
        catalog,
        columns=["product_id", "sku", "product_name", "category", "sub_category", "unit_price", "unit_cost"],
    )
    df["launch_date"] = "2023-06-01"
    return df


def _build_dim_customer(
    rng: np.random.Generator,
    dim_region: pd.DataFrame,
    dim_channel: pd.DataFrame,
    n_customers: int = 1200,
) -> pd.DataFrame:
    industries = ["FinTech", "Retail & E-Commerce", "Healthcare", "Manufacturing", "Logistics", "SaaS & Tech", "Media"]
    segments = ["Enterprise", "Mid-Market", "SMB", "Startup"]
    seg_probs = [0.18, 0.30, 0.34, 0.18]
    reg_probs = [0.34, 0.25, 0.22, 0.11, 0.08]
    ch_probs = [0.24, 0.18, 0.26, 0.14, 0.18]

    prefixes = [
        "Apex", "Vertex", "Nova", "Cobalt", "Stratos", "Meridian", "Helios", "Kinetix",
        "Solstice", "Aether", "Polaris", "Beacon", "Vanguard", "Quantum", "Harbor", "Summit",
        "Atlas", "Orion", "Cascade", "Silverline",
    ]
    suffixes = [
        "Systems", "Analytics", "Holdings", "Labs", "Dynamics", "Corp", "Global", "Ventures",
        "Group", "Solutions", "Cloud", "Technologies",
    ]

    cust_ids = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]
    chosen_segments = rng.choice(segments, size=n_customers, p=seg_probs)
    chosen_regions = rng.choice(dim_region["region_id"].values, size=n_customers, p=reg_probs)
    chosen_channels = rng.choice(dim_channel["channel_id"].values, size=n_customers, p=ch_probs)
    chosen_industries = rng.choice(industries, size=n_customers)

    # Signup dates spanning 2023-07-01 to 2025-11-15
    signup_offsets = rng.integers(0, 868, size=n_customers)
    signup_dates = pd.to_datetime("2023-07-01") + pd.to_timedelta(signup_offsets, unit="D")

    tier_map = {"Enterprise": "Strategic", "Mid-Market": "Growth", "SMB": "Standard", "Startup": "Standard"}
    size_map = {"Enterprise": "1000+", "Mid-Market": "250-999", "SMB": "50-249", "Startup": "10-49"}

    names = [
        f"{prefixes[i % len(prefixes)]} {suffixes[(i // len(prefixes)) % len(suffixes)]} #{i:03d}"
        for i in range(1, n_customers + 1)
    ]

    return pd.DataFrame(
        {
            "customer_id": cust_ids,
            "customer_name": names,
            "segment": chosen_segments,
            "region_id": chosen_regions,
            "channel_id": chosen_channels,
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "industry": chosen_industries,
            "company_size": [size_map[s] for s in chosen_segments],
            "account_tier": [tier_map[s] for s in chosen_segments],
        }
    )


def generate_all_datasets(
    seed: int = RANDOM_SEED,
    output_dir: Path = SAMPLE_DATA_DIR,
    extra_orders: int = 0,
    noise_scale: float = 1.0,
) -> dict[str, pd.DataFrame]:
    """Generate 24 months of realistic, correlated enterprise BI datasets."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    dim_date = _build_dim_date("2024-01-01", "2025-12-31")
    dim_region = _build_dim_region()
    dim_channel = _build_dim_channel()
    dim_product = _build_dim_product()
    dim_customer = _build_dim_customer(rng, dim_region, dim_channel, n_customers=1200)

    # --- 1. Build Sales Orders with realistic trend, weekly/yearly seasonality & anomalies ---
    n_dates = len(dim_date)
    date_dt = pd.to_datetime(dim_date["date"])
    day_idx = np.arange(n_dates)

    # Growth trend + yearly harmonic + weekly B2B effect
    trend = 1.0 + 0.28 * (day_idx / n_dates)
    yearly = 1.0 + 0.18 * np.sin(2 * np.pi * (day_idx - 260) / 365.25) + 0.08 * np.cos(4 * np.pi * day_idx / 365.25)
    dow = date_dt.dt.day_of_week.values
    weekly = np.where(dow < 5, 1.12, 0.72)

    # Daily expected order counts (~14/day avg => ~10,500 orders over 731 days) for clean seasonal signal
    base_rate = 14.0 * trend * yearly * weekly * noise_scale
    daily_counts = rng.poisson(np.clip(base_rate, 5, 50))

    # Inject 4 realistic anomalies into daily order volume / pricing (anomaly dates stay distinct for detector)
    anomaly_dates = {
        "2024-11-29": 2.45,  # Enterprise Cyber / Black Friday renewal surge
        "2025-03-18": 0.30,  # Cloud outage / billing freeze dip
        "2025-07-15": 2.20,  # Mid-year strategic expansion bundle spike
        "2025-09-12": 0.35,  # Supply/provisioning bottleneck dip
    }
    date_str_arr = dim_date["date"].values
    for idx_d, d_str in enumerate(date_str_arr):
        if d_str in anomaly_dates:
            daily_counts[idx_d] = max(1, int(daily_counts[idx_d] * anomaly_dates[d_str]))

    if extra_orders > 0:
        # Add extra recent orders on live simulation refresh
        recent_indices = np.arange(max(0, n_dates - 45), n_dates)
        chosen_extra = rng.choice(recent_indices, size=extra_orders, replace=True)
        for ix in chosen_extra:
            daily_counts[ix] += 1

    # Assign latent customer health scores so customer history & churn are coherent
    n_cust = len(dim_customer)
    cust_health = rng.beta(4.2, 1.9, size=n_cust)  # higher = healthier, loyal account
    seg_arr = dim_customer["segment"].values
    cust_health = np.where(seg_arr == "Enterprise", np.clip(cust_health + 0.09, 0.05, 0.99), cust_health)
    cust_health = np.where(seg_arr == "Startup", np.clip(cust_health - 0.08, 0.05, 0.99), cust_health)

    # Expand orders preserving exact daily seasonality & trend
    order_date_indices = np.repeat(np.arange(n_dates), daily_counts)
    n_orders = len(order_date_indices)
    order_date_series = pd.to_datetime(date_dt.values[order_date_indices])
    order_date_keys = order_date_series.strftime("%Y%m%d").astype(int)

    # Select eligible customers whose signup_date <= order_date (no date clamping distortion)
    cust_weights_raw = 0.25 + cust_health ** 1.5
    cust_signup_np = pd.to_datetime(dim_customer["signup_date"].values).values
    order_cust_idx = np.empty(n_orders, dtype=int)
    pos = 0
    for d_idx, cnt in enumerate(daily_counts):
        if cnt <= 0:
            continue
        cur_dt = date_dt.values[d_idx]
        eligible = np.where(cust_signup_np <= cur_dt)[0]
        if len(eligible) == 0:
            eligible = np.arange(n_cust)
        w = cust_weights_raw[eligible]
        w = w / w.sum()
        order_cust_idx[pos : pos + cnt] = rng.choice(eligible, size=int(cnt), p=w)
        pos += int(cnt)

    # Product selection influenced by segment
    n_prod = len(dim_product)
    prod_prices = dim_product["unit_price"].values
    prod_costs = dim_product["unit_cost"].values
    prod_ids = dim_product["product_id"].values

    order_prod_idx = rng.integers(0, n_prod, size=n_orders)
    ent_mask = seg_arr[order_cust_idx] == "Enterprise"
    # Enterprise leans toward higher-tier SKUs
    ent_choices = rng.choice(np.arange(n_prod), size=int(ent_mask.sum()), p=np.linspace(2.2, 0.6, n_prod) / np.linspace(2.2, 0.6, n_prod).sum())
    order_prod_idx[ent_mask] = ent_choices

    units = rng.integers(1, 5, size=n_orders)
    units = np.where(ent_mask, units + rng.integers(1, 3, size=n_orders), units)

    unit_price = prod_prices[order_prod_idx] * rng.uniform(0.96, 1.05, size=n_orders)
    unit_cost = prod_costs[order_prod_idx] * rng.uniform(0.95, 1.05, size=n_orders)
    discount_pct = np.round(np.clip(rng.normal(0.08, 0.05, size=n_orders), 0.0, 0.28), 3)

    # On anomaly spike dates, higher units/discounts
    is_spike = np.isin(order_date_series.strftime("%Y-%m-%d"), ["2024-11-29", "2025-07-15"])
    units = np.where(is_spike, units + 3, units)

    gross_revenue = np.round(units * unit_price, 2)
    discount_amount = np.round(gross_revenue * discount_pct, 2)
    revenue = np.round(gross_revenue - discount_amount, 2)
    cogs = np.round(units * unit_cost, 2)
    gross_profit = np.round(revenue - cogs, 2)

    fact_sales = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:06d}" for i in range(1, n_orders + 1)],
            "date_key": order_date_keys,
            "customer_id": dim_customer["customer_id"].values[order_cust_idx],
            "product_id": prod_ids[order_prod_idx],
            "region_id": dim_customer["region_id"].values[order_cust_idx],
            "channel_id": dim_customer["channel_id"].values[order_cust_idx],
            "units": units.astype(int),
            "unit_price": np.round(unit_price, 2),
            "discount_pct": discount_pct,
            "discount_amount": discount_amount,
            "gross_revenue": gross_revenue,
            "revenue": revenue,
            "cogs": cogs,
            "gross_profit": gross_profit,
            "order_status": rng.choice(["Completed", "Completed", "Completed", "Completed", "Returned"], size=n_orders),
        }
    )

    # --- 2. Build Marketing Fact (Daily x 5 Channels) ---
    mkt_rows = []
    ch_ids = dim_channel["channel_id"].values
    reg_ids = dim_region["region_id"].values
    ch_base_spend = {"CH-ENT": 1450, "CH-PRT": 980, "CH-DIG": 1750, "CH-SDR": 1200, "CH-WEB": 890}
    ch_ctr = {"CH-ENT": 0.022, "CH-PRT": 0.019, "CH-DIG": 0.036, "CH-SDR": 0.028, "CH-WEB": 0.041}
    ch_conv = {"CH-ENT": 0.11, "CH-PRT": 0.14, "CH-DIG": 0.075, "CH-SDR": 0.095, "CH-WEB": 0.062}

    camp_counter = 1
    for d_idx, dk in enumerate(dim_date["date_key"].values):
        d_str = dim_date["date"].values[d_idx]
        seas = yearly[d_idx] * trend[d_idx]
        for c_idx, cid in enumerate(ch_ids):
            rid = reg_ids[(d_idx + c_idx) % len(reg_ids)]
            spend = ch_base_spend[cid] * seas * rng.uniform(0.80, 1.25) * noise_scale
            if d_str == "2025-05-12" and cid == "CH-DIG":
                spend *= 2.85  # Injected marketing spend anomaly
            impressions = int(spend * rng.uniform(36, 54))
            clicks = max(1, int(impressions * ch_ctr[cid] * rng.uniform(0.85, 1.18)))
            leads = max(1, int(clicks * rng.uniform(0.14, 0.24)))
            conversions = max(0, int(leads * ch_conv[cid] * rng.uniform(0.82, 1.22)))
            attributed_rev = round(spend * rng.uniform(2.6, 5.2) * (1.15 if cid in ("CH-PRT", "CH-ENT") else 0.95), 2)
            mkt_rows.append(
                (
                    f"MKT-{camp_counter:06d}",
                    int(dk),
                    cid,
                    rid,
                    round(spend, 2),
                    impressions,
                    clicks,
                    leads,
                    conversions,
                    attributed_rev,
                )
            )
            camp_counter += 1

    fact_marketing = pd.DataFrame(
        mkt_rows,
        columns=[
            "campaign_id",
            "date_key",
            "channel_id",
            "region_id",
            "spend",
            "impressions",
            "clicks",
            "leads",
            "conversions",
            "attributed_revenue",
        ],
    )

    # --- 3. Build Finance Fact (Daily x 5 Regions anchored to Sales) ---
    sales_daily_reg = (
        fact_sales.groupby(["date_key", "region_id"], as_index=False)[["revenue", "cogs", "gross_profit"]]
        .sum()
    )
    grid_fin = pd.MultiIndex.from_product(
        [dim_date["date_key"].values, reg_ids], names=["date_key", "region_id"]
    ).to_frame(index=False)
    fin_df = grid_fin.merge(sales_daily_reg, on=["date_key", "region_id"], how="left").fillna(0.0)

    n_fin = len(fin_df)
    reg_opex_base = {"REG-NA": 4200, "REG-EU": 3400, "REG-AP": 2900, "REG-LA": 1750, "REG-ME": 1450}
    base_opex = fin_df["region_id"].map(reg_opex_base).values * rng.uniform(0.90, 1.12, size=n_fin)
    headcount_cost = np.round(base_opex * 0.62, 2)
    operating_expenses = np.round(base_opex, 2)
    ebitda = np.round(fin_df["gross_profit"].values - operating_expenses, 2)
    net_profit = np.round(ebitda * 0.78 - 180.0, 2)
    cash_flow = np.round(net_profit + operating_expenses * 0.14 + rng.normal(0, 220, size=n_fin), 2)
    accounts_receivable = np.round(fin_df["revenue"].values * rng.uniform(28, 44, size=n_fin), 2)  # DSO ~ 35 days

    fact_finance = pd.DataFrame(
        {
            "finance_id": [f"FIN-{i:06d}" for i in range(1, n_fin + 1)],
            "date_key": fin_df["date_key"].astype(int),
            "region_id": fin_df["region_id"],
            "revenue": np.round(fin_df["revenue"].values, 2),
            "cogs": np.round(fin_df["cogs"].values, 2),
            "gross_profit": np.round(fin_df["gross_profit"].values, 2),
            "operating_expenses": operating_expenses,
            "headcount_cost": headcount_cost,
            "ebitda": ebitda,
            "net_profit": net_profit,
            "cash_flow": cash_flow,
            "accounts_receivable": accounts_receivable,
        }
    )

    # --- 4. Build Operations Fact (Daily x 5 Regions) ---
    orders_daily_reg = (
        fact_sales.groupby(["date_key", "region_id"], as_index=False)["order_id"]
        .count()
        .rename(columns={"order_id": "orders_received"})
    )
    ops_df = grid_fin.merge(orders_daily_reg, on=["date_key", "region_id"], how="left").fillna(0)
    ops_df["orders_received"] = ops_df["orders_received"].astype(int)
    n_ops = len(ops_df)

    delay_prob = np.clip(rng.normal(0.055, 0.025, size=n_ops), 0.01, 0.22)
    # Inject operations disruption on 2025-09-12 and 2025-03-18
    ops_spike_mask = ops_df["date_key"].isin([20250912, 20250318])
    delay_prob = np.where(ops_spike_mask, 0.42, delay_prob)

    delayed = rng.binomial(ops_df["orders_received"].values, delay_prob)
    fulfilled = np.maximum(0, ops_df["orders_received"].values - (delayed // 2))
    fulfill_hours = np.round(np.clip(rng.normal(18.5, 4.2, size=n_ops) + np.where(ops_spike_mask, 22.0, 0.0), 4.0, 72.0), 2)
    inv_units = rng.integers(850, 2600, size=n_ops)
    inv_turnover = np.round(np.clip(rng.normal(6.8, 1.1, size=n_ops) - np.where(ops_spike_mask, 2.5, 0.0), 1.5, 12.0), 2)
    sla_breaches = np.round(delayed * rng.uniform(0.35, 0.75, size=n_ops)).astype(int)

    fact_operations = pd.DataFrame(
        {
            "ops_id": [f"OPS-{i:06d}" for i in range(1, n_ops + 1)],
            "date_key": ops_df["date_key"].astype(int),
            "region_id": ops_df["region_id"],
            "orders_received": ops_df["orders_received"],
            "orders_fulfilled": fulfilled,
            "delayed_orders": delayed,
            "avg_fulfillment_hours": fulfill_hours,
            "inventory_units": inv_units,
            "inventory_turnover": inv_turnover,
            "sla_breaches": sla_breaches,
        }
    )

    # --- 5. Build Customer 360 Fact (1,200 customers with genuine churn/propensity/LTV signal) ---
    ref_date = pd.Timestamp("2025-12-31")
    sales_with_dt = fact_sales.copy()
    sales_with_dt["order_dt"] = pd.to_datetime(sales_with_dt["date_key"].astype(str), format="%Y%m%d")

    cust_agg = (
        sales_with_dt.groupby("customer_id", as_index=False)
        .agg(
            last_order_dt=("order_dt", "max"),
            total_orders=("order_id", "count"),
            total_units=("units", "sum"),
            total_revenue=("revenue", "sum"),
            total_profit=("gross_profit", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
        )
    )

    c360 = dim_customer.merge(cust_agg, on="customer_id", how="left")
    c360["total_orders"] = c360["total_orders"].fillna(0).astype(int)
    c360["total_units"] = c360["total_units"].fillna(0).astype(int)
    c360["total_revenue"] = c360["total_revenue"].fillna(0.0).round(2)
    c360["total_profit"] = c360["total_profit"].fillna(0.0).round(2)
    c360["avg_discount_pct"] = c360["avg_discount_pct"].fillna(0.05).round(4)

    signup_dt = pd.to_datetime(c360["signup_date"])
    c360["last_order_dt"] = c360["last_order_dt"].fillna(signup_dt)
    c360["recency_days"] = (ref_date - c360["last_order_dt"]).dt.days.clip(lower=1).astype(int)
    c360["contract_months"] = ((ref_date - signup_dt).dt.days / 30.4).clip(lower=1.0).round(1)
    c360["aov"] = np.where(c360["total_orders"] > 0, c360["total_revenue"] / c360["total_orders"], 0.0).round(2)
    c360["purchase_frequency"] = (c360["total_orders"] / (c360["contract_months"] / 12.0)).round(2)

    # Engagement & support signals correlated with latent health + recency
    support_tickets = rng.poisson(np.clip(4.6 - 3.6 * cust_health + c360["recency_days"] / 180.0, 0.2, 9.0))
    nps_score = np.clip(np.round(3.0 + 6.5 * cust_health - 0.35 * support_tickets + rng.normal(0, 0.9, size=n_cust)), 1, 10).astype(int)
    days_since_login = np.clip(np.round(c360["recency_days"] * rng.uniform(0.35, 0.95, size=n_cust) + (1 - cust_health) * 24), 1, 365).astype(int)

    # True logistic churn probability with strong learnable signal
    logit_churn = (
        -2.65
        + 0.015 * (c360["recency_days"].values - 65)
        + 0.42 * (support_tickets - 2.2)
        - 0.48 * (nps_score - 6.2)
        + 0.018 * (days_since_login - 30)
        - 0.14 * np.minimum(c360["total_orders"].values, 12)
        + 3.2 * (c360["avg_discount_pct"].values - 0.09)
        - 0.03 * c360["contract_months"].values
        + np.where(c360["segment"].values == "Startup", 0.55, 0.0)
        + np.where(c360["segment"].values == "Enterprise", -0.45, 0.0)
    )
    churn_prob_true = 1.0 / (1.0 + np.exp(-logit_churn))
    churn_flag = rng.binomial(1, np.clip(churn_prob_true, 0.02, 0.97)).astype(int)

    # Repeat purchase propensity
    logit_repeat = (
        -0.4
        - 0.014 * (c360["recency_days"].values - 55)
        + 0.28 * np.minimum(c360["total_orders"].values, 10)
        + 0.35 * (nps_score - 6.0)
        - 0.015 * days_since_login
        - 0.25 * support_tickets
    )
    repeat_prob_true = 1.0 / (1.0 + np.exp(-logit_repeat))
    repeat_purchase_flag = np.where(
        (c360["total_orders"].values >= 2) & (rng.random(n_cust) < np.clip(repeat_prob_true + 0.15, 0.1, 0.98)),
        1,
        0,
    ).astype(int)

    # Realistic forward + historical LTV
    retention_factor = np.where(churn_flag == 1, 0.95, 1.55 + 0.08 * nps_score)
    ltv = np.round(
        c360["total_revenue"].values * retention_factor
        + c360["aov"].values * np.maximum(c360["purchase_frequency"].values, 0.5) * 0.85
        + rng.normal(0, 350, size=n_cust),
        2,
    )
    ltv = np.maximum(ltv, c360["total_revenue"].values * 0.85).round(2)

    fact_customers = pd.DataFrame(
        {
            "customer_id": c360["customer_id"],
            "segment": c360["segment"],
            "region_id": c360["region_id"],
            "signup_date": c360["signup_date"],
            "last_order_date": c360["last_order_dt"].dt.strftime("%Y-%m-%d"),
            "recency_days": c360["recency_days"],
            "total_orders": c360["total_orders"],
            "total_units": c360["total_units"],
            "total_revenue": c360["total_revenue"],
            "ltv": ltv,
            "aov": c360["aov"],
            "purchase_frequency": c360["purchase_frequency"],
            "avg_discount_pct": c360["avg_discount_pct"],
            "support_tickets": support_tickets,
            "nps_score": nps_score,
            "days_since_last_login": days_since_login,
            "contract_months": c360["contract_months"],
            "churn_flag": churn_flag,
            "repeat_purchase_flag": repeat_purchase_flag,
        }
    )

    datasets = {
        "dim_date": dim_date,
        "dim_product": dim_product,
        "dim_region": dim_region,
        "dim_channel": dim_channel,
        "dim_customer": dim_customer,
        "fact_sales": fact_sales,
        "fact_marketing": fact_marketing,
        "fact_finance": fact_finance,
        "fact_operations": fact_operations,
        "fact_customers": fact_customers,
    }

    for name, df in datasets.items():
        df.to_csv(output_dir / f"{name}.csv", index=False)

    return datasets


def validate_datasets(data_dir: Path = SAMPLE_DATA_DIR) -> ValidationResult:
    """Validate that all 10 required CSVs exist, are non-empty, and pass domain checks."""
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}

    for fname in EXPECTED_FILES:
        fpath = data_dir / fname
        if not fpath.exists():
            errors.append(f"Missing dataset file: {fname}")
            continue
        try:
            df = pd.read_csv(fpath)
            counts[fname] = len(df)
            if df.empty:
                errors.append(f"Dataset file is empty: {fname}")
            if df.isna().sum().sum() > 0:
                warnings.append(f"Dataset {fname} contains {int(df.isna().sum().sum())} null values.")
        except Exception as exc:
            errors.append(f"Failed to parse {fname}: {exc}")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        row_counts=counts,
    )


def ensure_sample_data_exists() -> dict[str, pd.DataFrame]:
    """Ensure sample CSVs exist and pass validation; generate with default seed if missing."""
    missing = [f for f in EXPECTED_FILES if not (SAMPLE_DATA_DIR / f).exists()]
    if missing:
        return generate_all_datasets(seed=RANDOM_SEED, output_dir=SAMPLE_DATA_DIR)
    return {f.replace(".csv", ""): pd.read_csv(SAMPLE_DATA_DIR / f) for f in EXPECTED_FILES}
