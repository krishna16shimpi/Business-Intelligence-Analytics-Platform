"""Page 6: Customer Churn Intelligence — XGBoost, Propensity, LTV & SHAP Explainability."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.explainability import get_customer_top_factors
from utils.helpers import cached_ml_bundle
from utils.styling import render_empty_state, style_plotly_dark

buster = st.session_state.refresh_counter

with st.skeleton(height=360):
    bundle = cached_ml_bundle(cache_buster=buster)

ml = bundle["ml"]
explain = bundle["explain"]
scored = ml["scored_customers"].copy()

# Apply global filters if active
if st.session_state.global_regions:
    scored = scored[scored["region_name"].isin(st.session_state.global_regions)]
if st.session_state.global_segments:
    scored = scored[scored["segment"].isin(st.session_state.global_segments)]

if scored.empty:
    render_empty_state("No customer records match filters", "Broaden global region or segment filters.")
    st.stop()

# Model provenance badge
xgb_badge = "green" if ml["xgboost_available"] else "orange"
shap_badge = "green" if explain["shap_used"] else "orange"
with st.container(horizontal=True):
    st.badge(f"Churn Engine: {ml['primary_churn_engine']}", icon=":material/psychology:", color=xgb_badge)
    st.badge(f"Explainability: {explain['engine']}", icon=":material/insights:", color=shap_badge)
    st.badge(f"LTV Regressor: {ml['ltv_metrics']['engine']}", icon=":material/payments:", color="violet")

# KPI Cards
comp_df = ml["churn_comparison"]
best_row = comp_df[comp_df["Model"] == ml["primary_churn_engine"]].iloc[0]
crit_cnt = int((scored["risk_category"] == "Critical").sum())
high_cnt = int((scored["risk_category"] == "High").sum())

with st.grid(4, row_height=130, gap="medium"):
    st.metric("Churn Model ROC-AUC", f"{best_row['ROC-AUC']:.4f}", f"F1: {best_row['F1 Score']:.4f} · Acc: {best_row['Accuracy']:.1%}", border=True, height="stretch")
    st.metric("High & Critical Risk Accounts", f"{crit_cnt + high_cnt:,}", f"{crit_cnt} Critical · {high_cnt} High", border=True, height="stretch")
    st.metric("Purchase Propensity ROC-AUC", f"{ml['propensity_metrics']['roc_auc']:.4f}", f"F1: {ml['propensity_metrics']['f1']:.4f}", border=True, height="stretch")
    st.metric("LTV Regression MAE", f"${ml['ltv_metrics']['mae']:,.0f}", f"R²: {ml['ltv_metrics']['r2']:.4f} · RMSE: ${ml['ltv_metrics']['rmse']:,.0f}", border=True, height="stretch")

st.space("small")

tab_risk, tab_shap, tab_eval = st.tabs(["Customer Risk & Retention Queue", "SHAP Explainability (Global & Local)", "Model Evaluation & ROC"])

with tab_risk:
    c_f1, c_f2 = st.columns([1.2, 1.0])
    risk_cats = c_f1.multiselect(
        "Filter Risk Category",
        options=["Critical", "High", "Medium", "Low"],
        default=["Critical", "High"],
        key="churn_risk_ms",
    )
    search_cust = c_f2.text_input("Search Customer ID or Name", placeholder="e.g., CUST-0012 or Apex", key="churn_search")

    filtered_risk = scored[scored["risk_category"].isin(risk_cats)].copy()
    if search_cust.strip():
        q_s = search_cust.strip().lower()
        filtered_risk = filtered_risk[
            filtered_risk["customer_id"].str.lower().str.contains(q_s)
            | filtered_risk["customer_name"].str.lower().str.contains(q_s)
        ]

    filtered_risk = filtered_risk.sort_values("risk_score", ascending=False)
    display_cols = [
        "customer_id",
        "customer_name",
        "segment",
        "region_name",
        "risk_score",
        "risk_category",
        "purchase_propensity",
        "predicted_ltv",
        "recency_days",
        "support_tickets",
        "nps_score",
        "retention_action",
    ]
    if filtered_risk.empty:
        render_empty_state("No matching at-risk customers", "Adjust the risk category filter or search query.")
    else:
        st.dataframe(
            filtered_risk[display_cols],
            hide_index=True,
            width="stretch",
            height=380,
            alt="Scored customer churn risk table with purchase propensity, predicted LTV, and suggested retention actions",
        )
        st.download_button(
            "Export Churn & Propensity Predictions (CSV)",
            data=filtered_risk[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="vantagebi_churn_predictions.csv",
            mime="text/csv",
            icon=":material/download:",
        )

with tab_shap:
    c_glob, c_loc = st.columns([1.0, 1.15], gap="medium")
    with c_glob:
        with st.container(border=True):
            st.markdown("**Global feature importance (Mean |SHAP|)**")
            st.caption(f"Computed directly from {explain['engine']} — never fabricated.")
            g_df = explain["global_importance"].sort_values("importance", ascending=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": g_df},
                    "xAxis": {"type": "value"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Mean |SHAP|",
                            "encode": {"x": "importance", "y": "feature"},
                            "itemStyle": {"color": "#7C3AED"},
                        }
                    ],
                },
                height=340,
                alt="Global SHAP feature importance ranking for customer churn prediction",
                key="churn_global_shap_chart",
            )

    with c_loc:
        with st.container(border=True):
            st.markdown("**Individual customer explanation (Top 5 factors)**")
            top_cust_opts = scored.sort_values("risk_score", ascending=False)["customer_id"].head(60).tolist()
            sel_cid = st.selectbox(
                "Inspect Customer Account",
                options=top_cust_opts,
                format_func=lambda cid: f"{cid} — {scored.loc[scored['customer_id']==cid, 'customer_name'].iloc[0]} (Risk {scored.loc[scored['customer_id']==cid, 'risk_score'].iloc[0]:.1f}%)",
                key="churn_local_cid",
            )
            cust_row = scored[scored["customer_id"] == sel_cid].iloc[0]
            st.caption(
                f"Risk: **{cust_row['risk_score']:.1f}% ({cust_row['risk_category']})** · "
                f"Propensity: **{cust_row['purchase_propensity']*100:.1f}%** · "
                f"Est. LTV: **${cust_row['predicted_ltv']:,.0f}**"
            )
            local_factors = get_customer_top_factors(explain, sel_cid, ml["X_all"], top_k=5)
            st.dataframe(local_factors, hide_index=True, width="stretch", height=210, alt="Top 5 individual SHAP drivers for selected customer")
            st.info(f"**Recommended Action:** {cust_row['retention_action']}", icon=":material/support_agent:")

with tab_eval:
    c_m1, c_m2 = st.columns(2, gap="medium")
    with c_m1:
        with st.container(border=True):
            st.markdown("**Model comparison on 25% stratified holdout**")
            st.dataframe(comp_df, hide_index=True, width="stretch", alt="Holdout classification benchmark comparing Logistic Regression, Random Forest, Gradient Boosting, and XGBoost")

            # Confusion Matrix for primary model
            cm = ml["churn_confusion_matrices"][ml["primary_churn_engine"]]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Retained", "Predicted Churned"],
                y=["Actual Retained", "Actual Churned"],
                color_continuous_scale="Purples",
            )
            fig_cm.update_coloraxes(showscale=False)
            fig_cm = style_plotly_dark(fig_cm, title=f"{ml['primary_churn_engine']} Confusion Matrix", height=270)
            st.plotly_chart(fig_cm, width="stretch", alt="Confusion matrix for primary churn model", key="churn_cm_plot")

    with c_m2:
        with st.container(border=True):
            st.markdown("**ROC curves across candidate classifiers**")
            fig_roc = go.Figure()
            for m_name, pts in ml["churn_roc_curves"].items():
                auc_val = float(comp_df.loc[comp_df["Model"] == m_name, "ROC-AUC"].iloc[0])
                fig_roc.add_trace(go.Scatter(x=pts["fpr"], y=pts["tpr"], mode="lines", name=f"{m_name} (AUC={auc_val:.3f})"))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748B"), name="Random"))
            fig_roc.update_xaxes(title_text="False Positive Rate")
            fig_roc.update_yaxes(title_text="True Positive Rate")
            fig_roc = style_plotly_dark(fig_roc, height=400)
            st.plotly_chart(fig_roc, width="stretch", alt="ROC curve comparison across trained churn classifiers", key="churn_roc_plot")
