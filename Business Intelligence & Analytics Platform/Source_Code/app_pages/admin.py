"""Page 11: Admin & Settings — Warehouse Diagnostics, RBAC, Validation & Telemetry Logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.authentication import ROLE_PERMISSIONS
from core.config import (
    AUDIT_LOG_PATH,
    FORECAST_LOG_PATH,
    GENAI_LOG_PATH,
    OPENAI_API_KEY,
    PROJECT_CODE,
    REFRESH_LOG_PATH,
    STUDENT_ID,
    STUDENT_NAME,
)
from core.data_loader import validate_datasets
from core.database import get_warehouse_inventory
from core.forecasting import PROPHET_AVAILABLE
from core.explainability import SHAP_AVAILABLE
from core.prediction import XGBOOST_AVAILABLE
from core.logging_utils import read_log_df
from utils.helpers import trigger_live_data_refresh

user = st.session_state.vbi_user
role = user["role"]

# System Health Summary
with st.grid(4, row_height=125, gap="medium"):
    st.metric("Warehouse Engine", "DuckDB Local", "Star Schema (5 Facts / 5 Dims)", border=True, height="stretch")
    st.metric("XGBoost & SHAP", "Active" if (XGBOOST_AVAILABLE and SHAP_AVAILABLE) else "Partial Fallback", f"XGB={XGBOOST_AVAILABLE} · SHAP={SHAP_AVAILABLE}", border=True, height="stretch")
    st.metric("Forecasting Engine", "Prophet" if PROPHET_AVAILABLE else "Fourier-Ridge ML", "Weekly + Yearly Seasonality", border=True, height="stretch")
    st.metric("GenAI / NLQ Mode", "OpenAI + Local" if OPENAI_API_KEY else "Local Rule Engine", "Zero external key required", border=True, height="stretch")

st.space("small")

tab_wh, tab_rbac, tab_logs = st.tabs(["Warehouse & Validation", "RBAC Access Matrix", "Audit, GenAI, Forecast & Refresh Logs"])

with tab_wh:
    c_inv, c_val = st.columns([1.2, 1.0], gap="medium")
    with c_inv:
        with st.container(border=True):
            st.markdown("**DuckDB Star Schema Inventory**")
            inv_df = get_warehouse_inventory()
            st.dataframe(inv_df, hide_index=True, width="stretch", height=340, alt="DuckDB warehouse tables and analytical views inventory")
    with c_val:
        with st.container(border=True):
            st.markdown("**CSV Dataset Integrity Validation**")
            val_res = validate_datasets()
            if val_res.valid:
                st.success("All 10 star-schema CSV datasets passed integrity & non-empty validation.", icon=":material/verified:")
            else:
                st.error("; ".join(val_res.errors))
            if val_res.warnings:
                st.warning("; ".join(val_res.warnings))

            counts_df = pd.DataFrame(
                [{"Dataset": k, "Rows": v} for k, v in val_res.row_counts.items()]
            )
            st.dataframe(counts_df, hide_index=True, width="stretch", height=220, alt="Row counts per CSV dataset")

            if st.button("Trigger Live Simulator Refresh", type="primary", width="stretch", icon=":material/autorenew:", key="admin_refresh_btn"):
                with st.spinner("Refreshing warehouse & re-scoring ML pipelines..."):
                    res = trigger_live_data_refresh(user["username"], role)
                st.success(f"Refresh completed: {res['rows_sales']:,} sales rows, {res['anomalies_detected']} anomalies ({res['duration_ms']:.0f} ms).")

with tab_rbac:
    with st.container(border=True):
        st.markdown(f"**Role-Based Access Control Matrix ({PROJECT_CODE} · {STUDENT_NAME} / {STUDENT_ID})**")
        st.caption("Local demonstration RBAC system — controls sidebar navigation and privileged operational actions.")
        rbac_rows = []
        for r_name, meta in ROLE_PERMISSIONS.items():
            rbac_rows.append(
                {
                    "Role": r_name,
                    "Scope": meta["scope"],
                    "Can Export": meta["can_export"],
                    "Can Refresh Data": meta["can_refresh"],
                    "Admin Access": meta["can_admin"],
                    "Permitted Pages": ", ".join(meta["pages"]),
                }
            )
        st.dataframe(pd.DataFrame(rbac_rows), hide_index=True, width="stretch", alt="RBAC permissions matrix across all seven demo roles")

with tab_logs:
    log_choice = st.segmented_control(
        "Select Telemetry Log",
        options=["Audit Log", "GenAI / NLQ Log", "Forecast Log", "Refresh Log"],
        default="Audit Log",
        required=True,
        key="admin_log_seg",
    )
    path_map = {
        "Audit Log": AUDIT_LOG_PATH,
        "GenAI / NLQ Log": GENAI_LOG_PATH,
        "Forecast Log": FORECAST_LOG_PATH,
        "Refresh Log": REFRESH_LOG_PATH,
    }
    log_df = read_log_df(path_map[log_choice], limit=200)
    if log_df.empty:
        st.info(f"No entries recorded yet in {log_choice}.")
    else:
        st.dataframe(log_df, hide_index=True, width="stretch", height=340, alt=f"{log_choice} telemetry records")
        st.download_button(
            f"Download {log_choice} (CSV)",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=path_map[log_choice].name,
            mime="text/csv",
            icon=":material/download:",
        )
