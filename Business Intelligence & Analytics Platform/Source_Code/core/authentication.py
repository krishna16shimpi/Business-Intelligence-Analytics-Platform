"""Role-Based Access Control (RBAC) for Demo Enterprise BI Personas.

NOTE: This is a local demonstration authentication system for project evaluation,
not production-grade enterprise SSO/IAM.
"""

from __future__ import annotations

from typing import Any

ALL_SECTIONS = [
    "Executive Overview",
    "KPI Deep Dive",
    "Data Explorer",
    "Customer Segmentation",
    "Revenue & Demand Forecasts",
    "Customer Churn Intelligence",
    "Anomaly Detection",
    "Natural Language Analytics",
    "Reports & Exports",
    "What-If Simulator",
    "Admin & Settings",
]

ROLE_PERMISSIONS: dict[str, dict[str, Any]] = {
    "Executive": {
        "pages": [
            "Executive Overview",
            "KPI Deep Dive",
            "Revenue & Demand Forecasts",
            "Customer Churn Intelligence",
            "Anomaly Detection",
            "Natural Language Analytics",
            "Reports & Exports",
            "What-If Simulator",
        ],
        "can_export": True,
        "can_refresh": True,
        "can_admin": False,
        "scope": "C-Suite Strategic & Board Visibility",
    },
    "Finance": {
        "pages": [
            "Executive Overview",
            "KPI Deep Dive",
            "Data Explorer",
            "Revenue & Demand Forecasts",
            "Anomaly Detection",
            "Natural Language Analytics",
            "Reports & Exports",
            "What-If Simulator",
        ],
        "can_export": True,
        "can_refresh": False,
        "can_admin": False,
        "scope": "P&L, EBITDA, Cash Flow, DSO & Scenario Modeling",
    },
    "Marketing": {
        "pages": [
            "Executive Overview",
            "KPI Deep Dive",
            "Data Explorer",
            "Customer Segmentation",
            "Customer Churn Intelligence",
            "Natural Language Analytics",
            "Reports & Exports",
        ],
        "can_export": True,
        "can_refresh": False,
        "can_admin": False,
        "scope": "CAC, ROAS, RFM Segments & Campaign Attribution",
    },
    "Sales": {
        "pages": [
            "Executive Overview",
            "KPI Deep Dive",
            "Customer Segmentation",
            "Revenue & Demand Forecasts",
            "Customer Churn Intelligence",
            "Natural Language Analytics",
            "What-If Simulator",
        ],
        "can_export": True,
        "can_refresh": False,
        "can_admin": False,
        "scope": "Pipeline Revenue, Regional Growth & Account Retention",
    },
    "Operations": {
        "pages": [
            "Executive Overview",
            "KPI Deep Dive",
            "Data Explorer",
            "Anomaly Detection",
            "Natural Language Analytics",
            "Reports & Exports",
        ],
        "can_export": True,
        "can_refresh": False,
        "can_admin": False,
        "scope": "Fulfillment SLA, Delayed Orders & Inventory Turnover",
    },
    "Analyst": {
        "pages": [
            "Executive Overview",
            "KPI Deep Dive",
            "Data Explorer",
            "Customer Segmentation",
            "Revenue & Demand Forecasts",
            "Customer Churn Intelligence",
            "Anomaly Detection",
            "Natural Language Analytics",
            "Reports & Exports",
            "What-If Simulator",
        ],
        "can_export": True,
        "can_refresh": True,
        "can_admin": False,
        "scope": "Full Self-Service SQL, ML Diagnostics & Forecasting",
    },
    "Admin": {
        "pages": ALL_SECTIONS,
        "can_export": True,
        "can_refresh": True,
        "can_admin": True,
        "scope": "Full Platform Governance, Warehouse Refresh & Audit Logs",
    },
}

DEMO_USERS: list[dict[str, str]] = [
    {"username": "exec_demo", "full_name": "Elena Vance (VP Strategy)", "role": "Executive", "password": "DemoUser@2026"},
    {"username": "fin_demo", "full_name": "Marcus Weber (FP&A Director)", "role": "Finance", "password": "DemoUser@2026"},
    {"username": "mkt_demo", "full_name": "Priya Nair (Growth Lead)", "role": "Marketing", "password": "DemoUser@2026"},
    {"username": "sales_demo", "full_name": "Jordan Blake (VP Sales)", "role": "Sales", "password": "DemoUser@2026"},
    {"username": "ops_demo", "full_name": "Aarav Mehta (Ops Manager)", "role": "Operations", "password": "DemoUser@2026"},
    {"username": "analyst_demo", "full_name": "Krishna Shimpi (Lead BI Analyst)", "role": "Analyst", "password": "DemoUser@2026"},
    {"username": "admin_demo", "full_name": "System Administrator", "role": "Admin", "password": "DemoUser@2026"},
]


def get_demo_user(username: str) -> dict[str, str] | None:
    for u in DEMO_USERS:
        if u["username"] == username:
            return dict(u)
    return None


def get_demo_user_by_role(role: str) -> dict[str, str]:
    for u in DEMO_USERS:
        if u["role"] == role:
            return dict(u)
    return dict(DEMO_USERS[0])


def authenticate_demo_user(username: str, password: str) -> dict[str, str] | None:
    for u in DEMO_USERS:
        if u["username"] == username.strip() and u["password"] == password:
            return dict(u)
    return None


def get_allowed_pages(role: str) -> list[str]:
    return ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Analyst"])["pages"]


def has_permission(role: str, perm: str) -> bool:
    return bool(ROLE_PERMISSIONS.get(role, {}).get(perm, False))
