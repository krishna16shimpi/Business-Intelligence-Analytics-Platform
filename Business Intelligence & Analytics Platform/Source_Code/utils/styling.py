"""Enterprise UI helpers, BI card headers, definition drawers, and chart themes for VantageBI."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from core.config import PROJECT_CODE, STUDENT_ID, STUDENT_NAME, SYNTHETIC_LABEL
from core.metrics import load_semantic_metrics


def inject_vantage_css() -> None:
    """Apply subtle gradient accents and hover elevation without overriding Streamlit core chrome."""
    st.html(
        """
        <style>
        .vbi-topbar {
            background: linear-gradient(120deg, rgba(124, 58, 237, 0.14) 0%, rgba(56, 189, 248, 0.08) 55%, rgba(16, 21, 36, 0.92) 100%);
            border: 1px solid rgba(124, 58, 237, 0.28);
            border-radius: 12px;
            padding: 0.75rem 1.1rem;
            margin-bottom: 0.75rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            box-shadow: 0 8px 24px -12px rgba(124, 58, 237, 0.35);
        }
        .vbi-topbar-left {
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
        }
        .vbi-topbar-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.015em;
            margin: 0;
        }
        .vbi-topbar-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0;
        }
        .vbi-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: rgba(124, 58, 237, 0.18);
            color: #C4B5FD;
            border: 1px solid rgba(167, 139, 250, 0.32);
        }
        .vbi-pill-blue {
            background: rgba(56, 189, 248, 0.14);
            color: #7DD3FC;
            border-color: rgba(56, 189, 248, 0.30);
        }
        .vbi-brand-rail {
            background: linear-gradient(145deg, rgba(124, 58, 237, 0.22), rgba(79, 70, 229, 0.12));
            border: 1px solid rgba(139, 92, 246, 0.30);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            margin-bottom: 0.5rem;
        }
        .vbi-brand-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
        }
        .vbi-brand-meta {
            font-size: 0.72rem;
            color: #A5B4FC;
            margin-top: 0.1rem;
        }
        </style>
        """
    )


def render_top_command_bar(page_title: str, subtitle: str, role: str, username: str) -> None:
    """Render the sleek gradient SaaS top header bar."""
    st.html(
        f"""
        <div class="vbi-topbar">
          <div class="vbi-topbar-left">
            <div class="vbi-topbar-title">{html.escape(page_title)}</div>
            <div class="vbi-topbar-sub">{html.escape(subtitle)} · {html.escape(SYNTHETIC_LABEL)}</div>
          </div>
          <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
            <span class="vbi-pill vbi-pill-blue">{html.escape(role)}</span>
            <span class="vbi-pill">@{html.escape(username)} · {html.escape(PROJECT_CODE)}</span>
          </div>
        </div>
        """
    )


@st.dialog("Semantic Metric Definition", position="right", width="medium")
def open_metric_definition_drawer(metric_key: str) -> None:
    """Slide-over drawer showing the YAML semantic definition and SQL formula."""
    metrics = load_semantic_metrics()
    meta = metrics.get(metric_key)
    if not meta:
        st.warning(f"Metric '{metric_key}' was not found in the semantic layer.")
        return

    badge = ":green-badge[:material/verified: Certified KPI]" if meta.get("certified") else ":blue-badge[Operational KPI]"
    st.markdown(f"### {meta['display_name']}  {badge}")
    st.write(meta["description"])
    st.markdown("**SQL Aggregation Expression**")
    st.code(meta["expression"], language="sql")

    c1, c2 = st.columns(2)
    c1.metric("Base Warehouse View", meta["base_table"], border=True)
    c2.metric("Target Direction", meta["target_direction"].title(), border=True)

    st.markdown("**Supported Analytical Dimensions**")
    st.caption(", ".join(meta.get("supported_dimensions", [])))
    st.caption(f"Author: {STUDENT_NAME} ({STUDENT_ID}) · Semantic Layer v1.0")


def render_card_header(
    title: str,
    caption: str | None = None,
    *,
    certified: bool = False,
    metric_key: str | None = None,
    sql_preview: str | None = None,
    key_prefix: str = "card",
) -> Any:
    """Render standardized BI card header with certified badge, optional SQL popover, and definition drawer."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            badge = " :green-badge[:material/verified:]" if certified else ""
            st.markdown(f"**{title}**{badge}")
            if caption:
                st.caption(caption)
        controls = st.container(horizontal=True, horizontal_alignment="right", width="content")
        if sql_preview:
            with controls.popover("SQL", icon=":material/data_object:"):
                st.code(sql_preview, language="sql")
        if metric_key:
            action = controls.menu_button(
                ":material/more_vert:",
                [":material/menu_book: Metric definition"],
                type="tertiary",
                help="Inspect semantic definition",
                key=f"{key_prefix}_menu_{metric_key}",
            )
            if action:
                open_metric_definition_drawer(metric_key)
        return controls


def render_empty_state(title: str, description: str, icon: str = ":material/inbox:") -> None:
    """Render a clean, informative empty state inside a bordered container."""
    with st.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.caption(description)


def style_plotly_dark(fig: go.Figure, *, title: str = "", height: int = 350) -> go.Figure:
    """Apply consistent obsidian-violet theme styling to scientific/3D Plotly charts."""
    is_light = False
    try:
        is_light = st.context.theme.type == "light"
    except Exception:
        is_light = False

    txt = "#0F172A" if is_light else "#F1F5F9"
    grid = "rgba(15,23,42,0.08)" if is_light else "rgba(148,163,184,0.12)"
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=txt)) if title else None,
        height=height,
        margin=dict(l=28, r=18, t=40 if title else 20, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=12, color=txt),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hoverlabel=dict(bgcolor="#131B2E" if not is_light else "#FFFFFF", font_color=txt, bordercolor="#7C3AED"),
    )
    fig.update_xaxes(showgrid=False, linecolor=grid, zeroline=False)
    fig.update_yaxes(gridcolor=grid, linecolor=grid, zeroline=False)
    return fig
