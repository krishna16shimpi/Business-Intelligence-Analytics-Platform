"""VantageBI — Business Intelligence & Analytics Platform (AgentAI-044).

Main Streamlit multipage application entrypoint.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

SOURCE_ROOT = Path(__file__).resolve().parent
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from core.authentication import (
    DEMO_USERS,
    ROLE_PERMISSIONS,
    authenticate_demo_user,
    get_allowed_pages,
    get_demo_user,
    get_demo_user_by_role,
    has_permission,
)
from core.config import PROJECT_CODE, ROLES, SHORT_NAME, STUDENT_ID, STUDENT_NAME
from core.logging_utils import log_audit
from utils.helpers import (
    cached_anomalies,
    cached_filter_options,
    ensure_warehouse_ready,
    trigger_live_data_refresh,
)
from utils.styling import inject_vantage_css, render_top_command_bar

st.set_page_config(
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_warehouse_ready()
inject_vantage_css()

# Initialize global session state cleanly
if "vbi_user" not in st.session_state:
    qp_role = st.query_params.get("persona", "")
    st.session_state.vbi_user = get_demo_user_by_role(qp_role) if qp_role in ROLES else get_demo_user("exec_demo")
if "refresh_counter" not in st.session_state:
    st.session_state.refresh_counter = 0
if "global_period" not in st.session_state:
    st.session_state.global_period = "24M"
if "global_regions" not in st.session_state:
    st.session_state.global_regions = []
if "global_segments" not in st.session_state:
    st.session_state.global_segments = []


def _render_demo_login() -> None:
    st.html(
        f"""
        <div class="vbi-topbar">
          <div class="vbi-topbar-left">
            <div class="vbi-topbar-title">{html.escape(SHORT_NAME)} — Enterprise BI & Predictive Analytics</div>
            <div class="vbi-topbar-sub">Internship Project {html.escape(PROJECT_CODE)} · {html.escape(STUDENT_NAME)} ({html.escape(STUDENT_ID)})</div>
          </div>
          <span class="vbi-pill">Local Demo Authentication</span>
        </div>
        """
    )
    st.caption(
        "Security notice: This is a local demonstration authentication system for internship evaluation, "
        "not production enterprise SSO/IAM. Demo password for all accounts: `DemoUser@2026`."
    )

    col_form, col_accounts = st.columns([1.0, 1.4], gap="large")
    with col_form:
        with st.container(border=True):
            st.subheader("Sign in to VantageBI", anchor=False)
            with st.form("vbi_login_form"):
                username = st.text_input("Username", placeholder="e.g., exec_demo")
                password = st.text_input("Password", type="password", placeholder="DemoUser@2026")
                submit = st.form_submit_button("Sign in", type="primary", width="stretch", icon=":material/login:")
                if submit:
                    user = authenticate_demo_user(username, password)
                    if user:
                        st.session_state.vbi_user = user
                        log_audit(user["username"], user["role"], "LOGIN", "Authentication", "SUCCESS", "Form sign-in")
                        st.rerun()
                    else:
                        st.error("Invalid demo credentials. Check the sample accounts table on the right.")

    with col_accounts:
        with st.container(border=True):
            st.subheader("One-Click Demo Role Access", anchor=False)
            for acc in DEMO_USERS:
                c1, c2 = st.columns([3.2, 1.0], vertical_alignment="center")
                scope = ROLE_PERMISSIONS[acc["role"]]["scope"]
                c1.markdown(f"**{acc['role']}** (`{acc['username']}`) — {scope}")
                if c2.button("Launch", key=f"quick_login_{acc['username']}", width="stretch"):
                    st.session_state.vbi_user = dict(acc)
                    log_audit(acc["username"], acc["role"], "LOGIN", "Authentication", "SUCCESS", "Quick demo switch")
                    st.rerun()


user = st.session_state.vbi_user
if not user:
    _render_demo_login()
    st.stop()

role = user["role"]
username = user["username"]
allowed_titles = set(get_allowed_pages(role))

# Build RBAC-filtered multipage navigation
PAGES_DIR = Path(__file__).resolve().parent / "app_pages"
PAGE_REGISTRY = [
    (
        "Command Center",
        "Executive Overview",
        str(PAGES_DIR / "executive.py"),
        ":material/dashboard:",
        "Unified KPI scorecard, revenue & margin trends, channel ROAS, and AI executive digest.",
    ),
    (
        "Command Center",
        "KPI Deep Dive",
        str(PAGES_DIR / "kpi_deep_dive.py"),
        ":material/query_stats:",
        "Explore all 33 YAML semantic metrics across sales, finance, marketing, operations, and customers.",
    ),
    (
        "Command Center",
        "Data Explorer",
        str(PAGES_DIR / "explorer.py"),
        ":material/table_view:",
        "No-code self-service SQL builder with dynamic dimensions, filters, charts, CSV download, and saved reports.",
    ),
    (
        "Customer & Growth ML",
        "Customer Segmentation",
        str(PAGES_DIR / "segmentation.py"),
        ":material/workspaces:",
        "RFM KMeans clustering across 6 behavioral segments with interactive visuals and marketing playbooks.",
    ),
    (
        "Customer & Growth ML",
        "Revenue & Demand Forecasts",
        str(PAGES_DIR / "forecasts.py"),
        ":material/trending_up:",
        "Six-month Prophet / Fourier-Ridge seasonal forecasts with 80%/95% confidence bands and MAPE evaluation.",
    ),
    (
        "Customer & Growth ML",
        "Customer Churn Intelligence",
        str(PAGES_DIR / "churn.py"),
        ":material/person_alert:",
        "XGBoost churn probability, purchase propensity, LTV estimation, and SHAP feature attributions.",
    ),
    (
        "Autonomous AI & Monitoring",
        "Anomaly Detection",
        str(PAGES_DIR / "anomalies.py"),
        ":material/crisis_alert:",
        "Rolling Z-score and Isolation Forest anomaly detection across 7 business KPIs with root-cause narratives.",
    ),
    (
        "Autonomous AI & Monitoring",
        "Natural Language Analytics",
        str(PAGES_DIR / "nl_analytics.py"),
        ":material/chat:",
        "Conversational analytics powered by a strict SELECT-only DuckDB query engine with security guardrails.",
    ),
    (
        "Decision & Governance",
        "What-If Simulator",
        str(PAGES_DIR / "simulator.py"),
        ":material/tune:",
        "Interactive elasticity simulator for pricing, marketing budget, headcount, and discount scenarios.",
    ),
    (
        "Decision & Governance",
        "Reports & Exports",
        str(PAGES_DIR / "reports.py"),
        ":material/summarize:",
        "Generate downloadable board-style Executive PDF reports and filtered CSV analytical exports.",
    ),
    (
        "Decision & Governance",
        "Admin & Settings",
        str(PAGES_DIR / "admin.py"),
        ":material/admin_panel_settings:",
        "DuckDB warehouse inventory, RBAC matrix, ML model telemetry, data validation, and audit logs.",
    ),
]

nav_dict: dict[str, list[st.Page]] = {}
page_meta: dict[str, tuple[str, str]] = {}
for section, title, path, icon, help_txt in PAGE_REGISTRY:
    page_meta[title] = (icon, help_txt)
    if title in allowed_titles:
        nav_dict.setdefault(section, []).append(st.Page(path, title=title, icon=icon, help=help_txt))

if not nav_dict:
    st.error("No sections are permitted for your active role.")
    st.stop()

# Sidebar Identity, Role Switcher, and Live Simulator Trigger
with st.sidebar:
    st.html(
        f"""
        <div class="vbi-brand-rail">
          <div class="vbi-brand-name">&#9672; {html.escape(SHORT_NAME)}</div>
          <div class="vbi-brand-meta">{html.escape(PROJECT_CODE)} · Enterprise Analytics</div>
        </div>
        """
    )

current_page = st.navigation(nav_dict, position="sidebar")

with st.sidebar:
    st.divider()
    with st.expander("Profile & Role Switcher", icon=":material/account_circle:", expanded=False):
        st.caption(f"**{user['full_name']}**")
        st.caption(ROLE_PERMISSIONS[role]["scope"])
        selected_role = st.selectbox(
            "Demo Role",
            options=ROLES,
            index=ROLES.index(role),
            key="sidebar_role_select",
        )
        if selected_role != role:
            target = next((u for u in DEMO_USERS if u["role"] == selected_role), DEMO_USERS[0])
            st.session_state.vbi_user = dict(target)
            log_audit(target["username"], selected_role, "ROLE_SWITCH", "RBAC", "SUCCESS", f"Switched from {role}")
            st.rerun()

        if st.button("Sign out", width="stretch", icon=":material/logout:"):
            st.session_state.vbi_user = None
            st.rerun()

    if has_permission(role, "can_refresh"):
        if st.button("Refresh Data (Live Sim)", type="primary", width="stretch", icon=":material/autorenew:", key="sidebar_refresh_btn"):
            with st.spinner("Regenerating synthetic records, rebuilding DuckDB, and re-scoring ML..."):
                res = trigger_live_data_refresh(username, role)
            st.toast(f"Refreshed {res['rows_sales']:,} sales rows (Seed {res['seed']}) in {res['duration_ms']:.0f} ms")
            st.rerun()

    st.caption(f"{STUDENT_NAME} · ID {STUDENT_ID}")

# Global Filter & Top Header Bar
filter_opts = cached_filter_options(st.session_state.refresh_counter)
min_d = filter_opts["min_date"]
max_d = filter_opts["max_date"]

_, help_desc = page_meta.get(current_page.title, (":material/analytics:", "Enterprise analytics workspace"))
render_top_command_bar(current_page.title, help_desc, role, username)

# Compact top command toolbar: Period Pills + Global Filter Popover + Notifications Popover + Refresh Status
anom_preview = cached_anomalies(cache_buster=st.session_state.refresh_counter)
crit_cnt = anom_preview["critical_count"]
tot_anom = anom_preview["total_anomalies"]

with st.container(horizontal=True, vertical_alignment="center"):
    period_choice = st.segmented_control(
        "Time Window",
        options=["3M", "6M", "12M", "24M"],
        default=st.session_state.global_period,
        required=True,
        key="global_period_ctrl",
        label_visibility="collapsed",
    )
    st.session_state.global_period = period_choice

    with st.popover("Global Filters", icon=":material/filter_list:"):
        sel_regions = st.multiselect(
            "Regions",
            options=filter_opts["regions"],
            default=st.session_state.global_regions,
            key="global_regions_ms",
        )
        sel_segments = st.multiselect(
            "Customer Segments",
            options=filter_opts["segments"],
            default=st.session_state.global_segments,
            key="global_segments_ms",
        )
        st.session_state.global_regions = sel_regions
        st.session_state.global_segments = sel_segments
        if st.button("Reset Filters", icon=":material/restart_alt:", width="stretch"):
            st.session_state.global_regions = []
            st.session_state.global_segments = []
            st.session_state.global_period = "24M"
            st.rerun()

    with st.popover(f"Alerts ({tot_anom})", icon=":material/notifications_active:"):
        st.markdown(f"**{crit_cnt} Critical** · {tot_anom} Total Detected Anomalies")
        top_alerts = anom_preview["anomalies"].head(4)
        if top_alerts.empty:
            st.caption("No active anomalies detected.")
        else:
            for _, al in top_alerts.iterrows():
                sev_color = "red" if al["Severity"] == "Critical" else ("orange" if al["Severity"] == "High" else "blue")
                st.markdown(f":{sev_color}-badge[{al['Severity']}] **{al['Anomaly Date']}** — {al['KPI Affected']}")

    with st.popover("Profile", icon=":material/badge:"):
        st.markdown(f"**{user['full_name']}**")
        st.caption(f"Role: `{role}` | RBAC Scope: {ROLE_PERMISSIONS[role]['scope']}")
        st.caption("Demo local authentication mode.")

# Compute resolved start/end date from global period
end_ts = str(max_d)
months_map = {"3M": 3, "6M": 6, "12M": 12, "24M": 24}
import pandas as pd  # lightweight local calc

start_ts = (pd.Timestamp(max_d) - pd.DateOffset(months=months_map[period_choice]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
if start_ts < min_d:
    start_ts = min_d

st.session_state.resolved_start_date = start_ts
st.session_state.resolved_end_date = end_ts

active_reg_lbl = ", ".join(st.session_state.global_regions) if st.session_state.global_regions else "All Regions"
active_seg_lbl = ", ".join(st.session_state.global_segments) if st.session_state.global_segments else "All Segments"
st.caption(
    f":material/calendar_month: Window: **{start_ts} → {end_ts}** ({period_choice}) · "
    f"Regions: **{active_reg_lbl}** · Segments: **{active_seg_lbl}** · Refresh Cycle: **#{st.session_state.refresh_counter}**"
)

current_page.run()
