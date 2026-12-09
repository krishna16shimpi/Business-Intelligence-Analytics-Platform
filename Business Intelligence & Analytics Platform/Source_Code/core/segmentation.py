"""Customer Segmentation Engine: RFM Feature Engineering, Scaling, and KMeans Clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from core.config import RANDOM_SEED
from core.database import query_df

SEGMENT_METADATA: dict[str, dict[str, str]] = {
    "Champions": {
        "description": "Most recent, highest-frequency, and highest-spend accounts driving core enterprise ARR.",
        "strategy": "Invite to Executive Advisory Board, offer early access to beta modules, and pursue multi-year expansion.",
        "color": "#10B981",
    },
    "Loyal Customers": {
        "description": "Consistent repeat buyers with strong lifetime value and low support friction.",
        "strategy": "Cross-sell Analytics Add-ons, deploy loyalty tier perks, and request case studies / referrals.",
        "color": "#38BDF8",
    },
    "Potential Loyalists": {
        "description": "Recent buyers with moderate order counts showing strong upward engagement trajectory.",
        "strategy": "Run targeted onboarding workshops and bundle volume incentives to lock in annual commitment.",
        "color": "#7C3AED",
    },
    "New Customers": {
        "description": "Recently acquired accounts with low historical order count but fresh recency.",
        "strategy": "Deliver guided 30-60-90 day activation sequence and proactive Customer Success check-in.",
        "color": "#6366F1",
    },
    "At Risk": {
        "description": "Previously valuable accounts showing elevated recency gaps and declining engagement.",
        "strategy": "Trigger automated CSAT recovery play, assign executive sponsor, and offer tailored renewal terms.",
        "color": "#F59E0B",
    },
    "Hibernating": {
        "description": "Long-dormant accounts with high recency, low frequency, and minimal recent spend.",
        "strategy": "Run automated win-back campaign with product release highlights or sunset low-ROI outreach.",
        "color": "#F43F5E",
    },
}


def run_rfm_segmentation(n_clusters: int = 6) -> dict[str, Any]:
    """Perform RFM scoring, StandardScaler normalization, and KMeans clustering."""
    df = query_df(
        """
        SELECT
            customer_id,
            customer_name,
            segment AS account_segment,
            region_name,
            channel_name,
            recency_days,
            total_orders,
            total_revenue,
            ltv,
            aov,
            contract_months,
            nps_score,
            churn_flag
        FROM vw_customer_360
        ORDER BY customer_id
        """
    )

    rfm = df[["recency_days", "total_orders", "total_revenue"]].copy()
    rfm.columns = ["Recency", "Frequency", "Monetary"]

    # Log-transform skewed Frequency & Monetary before scaling for balanced KMeans geometry
    rfm_transformed = pd.DataFrame(
        {
            "Recency": rfm["Recency"].astype(float),
            "Frequency": np.log1p(rfm["Frequency"].astype(float)),
            "Monetary": np.log1p(np.maximum(rfm["Monetary"].astype(float), 0.0)),
        }
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm_transformed)

    # Compute elbow diagnostics for k=2..8
    elbow_rows = []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels_k = km_k.fit_predict(X_scaled)
        sil_k = silhouette_score(X_scaled, labels_k)
        elbow_rows.append({"k": k, "inertia": round(float(km_k.inertia_), 1), "silhouette": round(float(sil_k), 4)})

    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    sil_score = float(silhouette_score(X_scaled, clusters))

    df["cluster_id"] = clusters
    df["Recency"] = rfm["Recency"]
    df["Frequency"] = rfm["Frequency"]
    df["Monetary"] = rfm["Monetary"]

    # Map clusters deterministically to the 6 business segments via RFM composite ranking
    summary = (
        df.groupby("cluster_id", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            avg_contract_months=("contract_months", "mean"),
            total_revenue=("Monetary", "sum"),
            churn_rate=("churn_flag", "mean"),
        )
    )

    # Rank clusters: lower recency is better, higher frequency & monetary are better
    r_rank = summary["avg_recency"].rank(ascending=False)
    f_rank = summary["avg_frequency"].rank(ascending=True)
    m_rank = summary["avg_monetary"].rank(ascending=True)
    summary["rfm_score"] = r_rank + f_rank + 1.2 * m_rank

    ordered_ids = summary.sort_values("rfm_score", ascending=False)["cluster_id"].tolist()
    # Identify the newest low-recency low-tenure cluster among middle tiers for "New Customers"
    canonical_order = [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "New Customers",
        "At Risk",
        "Hibernating",
    ]
    cluster_to_name: dict[int, str] = {}
    if len(ordered_ids) == 6:
        # Assign top 2 -> Champions, Loyal; bottom 2 -> At Risk, Hibernating
        cluster_to_name[ordered_ids[0]] = "Champions"
        cluster_to_name[ordered_ids[1]] = "Loyal Customers"
        cluster_to_name[ordered_ids[4]] = "At Risk"
        cluster_to_name[ordered_ids[5]] = "Hibernating"
        mid_a, mid_b = ordered_ids[2], ordered_ids[3]
        tenure_a = float(summary.loc[summary["cluster_id"] == mid_a, "avg_contract_months"].iloc[0])
        tenure_b = float(summary.loc[summary["cluster_id"] == mid_b, "avg_contract_months"].iloc[0])
        if tenure_a <= tenure_b:
            cluster_to_name[mid_a] = "New Customers"
            cluster_to_name[mid_b] = "Potential Loyalists"
        else:
            cluster_to_name[mid_b] = "New Customers"
            cluster_to_name[mid_a] = "Potential Loyalists"
    else:
        for idx, cid in enumerate(ordered_ids):
            cluster_to_name[cid] = canonical_order[idx % len(canonical_order)]

    df["rfm_segment"] = df["cluster_id"].map(cluster_to_name)
    summary["rfm_segment"] = summary["cluster_id"].map(cluster_to_name)
    summary["description"] = summary["rfm_segment"].map(lambda s: SEGMENT_METADATA[s]["description"])
    summary["recommended_strategy"] = summary["rfm_segment"].map(lambda s: SEGMENT_METADATA[s]["strategy"])
    summary["color"] = summary["rfm_segment"].map(lambda s: SEGMENT_METADATA[s]["color"])
    summary["revenue_share_pct"] = (summary["total_revenue"] / summary["total_revenue"].sum() * 100.0).round(2)

    return {
        "customers": df,
        "segment_summary": summary.sort_values("total_revenue", ascending=False).reset_index(drop=True),
        "silhouette_score": round(sil_score, 4),
        "elbow_df": pd.DataFrame(elbow_rows),
        "segment_metadata": SEGMENT_METADATA,
    }
