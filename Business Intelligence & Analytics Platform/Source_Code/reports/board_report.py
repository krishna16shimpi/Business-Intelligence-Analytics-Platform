"""Board-Style Executive BI Report PDF Generator using ReportLab."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.config import PROJECT_CODE, PROJECT_NAME, STUDENT_ID, STUDENT_NAME, SYNTHETIC_LABEL


def build_executive_board_pdf(
    kpis: dict[str, dict[str, Any]],
    insights: dict[str, Any],
    regional_df: pd.DataFrame,
    segment_df: pd.DataFrame,
    forecast_summary: dict[str, Any] | None = None,
    anomalies_df: pd.DataFrame | None = None,
) -> bytes:
    """Generate a clean, board-ready PDF executive summary report in memory."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BoardTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1E1B4B"), spaceAfter=6
    )
    sub_style = ParagraphStyle(
        "BoardSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "BoardH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#4338CA"), spaceBefore=10, spaceAfter=6
    )
    body_style = ParagraphStyle("BoardBody", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)

    story: list[Any] = []
    story.append(Paragraph(f"{PROJECT_NAME} — Executive Board Digest", title_style))
    story.append(
        Paragraph(
            f"Project: {PROJECT_CODE} | Prepared by: {STUDENT_NAME} ({STUDENT_ID}) | "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Data: {SYNTHETIC_LABEL}",
            sub_style,
        )
    )

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary & AI Insights", h2_style))
    story.append(Paragraph(f"<i>Narrative Engine: {insights.get('engine_label', 'Local Analytics')}</i>", sub_style))
    story.append(Paragraph(insights.get("monthly_summary", ""), body_style))
    story.append(Paragraph(insights.get("weekly_summary", ""), body_style))

    # 2. Core KPI Scorecard
    story.append(Paragraph("2. Enterprise KPI Performance Scorecard", h2_style))
    kpi_rows = [["KPI Metric", "Measured Value", "Target Direction", "Semantic Table"]]
    for key in [
        "revenue", "total_orders", "average_order_value", "gross_margin",
        "net_profit", "ebitda", "cash_flow", "customer_acquisition_cost",
        "return_on_ad_spend", "churn_rate", "customer_lifetime_value", "fulfillment_rate",
    ]:
        if key in kpis:
            m = kpis[key]
            kpi_rows.append([m["display_name"], m["formatted"], m["target_direction"].title(), m["base_table"]])

    tbl = Table(kpi_rows, colWidths=[2.2 * inch, 1.3 * inch, 1.3 * inch, 2.0 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E1B4B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # 3. Regional Revenue Breakdown
    if regional_df is not None and not regional_df.empty:
        story.append(Paragraph("3. Regional Revenue & Profitability Breakdown", h2_style))
        reg_rows = [["Region", "Orders", "Revenue ($)", "Gross Profit ($)", "Margin (%)"]]
        for _, r in regional_df.iterrows():
            reg_rows.append(
                [
                    str(r.get("region_name", r.get("Region", ""))),
                    f"{int(r.get('orders', r.get('Orders', 0))):,}",
                    f"${float(r.get('revenue', r.get('Revenue', 0))):,.0f}",
                    f"${float(r.get('gross_profit', r.get('Gross_Profit', 0))):,.0f}",
                    f"{float(r.get('margin_pct', r.get('Margin_Pct', 0))):.1f}%",
                ]
            )
        rtbl = Table(reg_rows, colWidths=[1.8 * inch, 1.0 * inch, 1.4 * inch, 1.4 * inch, 1.2 * inch])
        rtbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312E81")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(rtbl)
        story.append(Spacer(1, 10))

    # 4. Customer Segmentation Summary
    if segment_df is not None and not segment_df.empty:
        story.append(Paragraph("4. Customer RFM Segmentation Summary", h2_style))
        seg_rows = [["Segment", "Accounts", "Avg Recency", "Avg Orders", "Total Revenue ($)", "Churn Rate"]]
        for _, s in segment_df.iterrows():
            seg_rows.append(
                [
                    str(s["rfm_segment"]),
                    f"{int(s['customer_count']):,}",
                    f"{float(s['avg_recency']):.0f}d",
                    f"{float(s['avg_frequency']):.1f}",
                    f"${float(s['total_revenue']):,.0f}",
                    f"{float(s['churn_rate']) * 100:.1f}%",
                ]
            )
        stbl = Table(seg_rows, colWidths=[1.6 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch, 1.3 * inch, 1.0 * inch])
        stbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312E81")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(stbl)
        story.append(Spacer(1, 10))

    # 5. Forecast & Anomalies
    if forecast_summary:
        story.append(Paragraph("5. Six-Month Revenue Forecast", h2_style))
        fm = forecast_summary.get("metrics", {})
        story.append(
            Paragraph(
                f"Engine: <b>{forecast_summary.get('engine', '')}</b> | "
                f"Holdout MAPE: <b>{fm.get('mape_pct', 0):.2f}%</b> | RMSE: <b>${fm.get('rmse', 0):,.0f}</b> | "
                f"Projected 6-Month Revenue: <b>${forecast_summary.get('forecast_total', 0):,.0f}</b> "
                f"(80% CI: ${forecast_summary.get('forecast_lower_80', 0):,.0f} – ${forecast_summary.get('forecast_upper_80', 0):,.0f}).",
                body_style,
            )
        )

    if anomalies_df is not None and not anomalies_df.empty:
        story.append(Paragraph("6. Top Detected Business Anomalies", h2_style))
        anom_rows = [["Date", "KPI Affected", "Detector", "Severity", "Actual", "Expected"]]
        for _, a in anomalies_df.head(8).iterrows():
            anom_rows.append(
                [
                    str(a["Anomaly Date"]),
                    str(a["KPI Affected"])[:26],
                    str(a["Detector"]),
                    str(a["Severity"]),
                    str(a["Actual Value"]),
                    str(a["Expected Value"]),
                ]
            )
        atbl = Table(anom_rows, colWidths=[1.0 * inch, 1.8 * inch, 1.2 * inch, 0.9 * inch, 0.95 * inch, 0.95 * inch])
        atbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7C2D12")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(atbl)
        story.append(Spacer(1, 10))

    # 7. Strategic Recommendations
    story.append(Paragraph("7. Strategic Board Recommendations", h2_style))
    story.append(Paragraph(insights.get("retention_recommendation", ""), body_style))
    for idx, rec in enumerate(insights.get("recommendations", []), start=1):
        story.append(Paragraph(f"{idx}. {rec}", body_style))

    doc.build(story)
    return buf.getvalue()
