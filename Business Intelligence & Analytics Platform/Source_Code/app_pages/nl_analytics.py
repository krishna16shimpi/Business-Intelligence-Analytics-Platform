"""Page 8: Natural Language Analytics — Conversational BI with Strict SQL Security Guardrails."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import query_df
from core.query_engine import EXAMPLE_PROMPTS, run_nl_query, validate_read_only_sql
from utils.styling import render_empty_state

user = st.session_state.vbi_user

if "nlq_history" not in st.session_state:
    st.session_state.nlq_history = []

with st.container(border=True):
    st.markdown("**Ask a business question in plain English**")
    st.caption(
        "Security Guardrails: Read-only SELECT queries only · Blocks DROP/DELETE/UPDATE/INSERT/ALTER/multi-statement SQL · "
        "Whitelisted DuckDB analytical views · Capped at 500 rows."
    )

    # Example prompt quick chips
    st.markdown("**Quick example questions:**")
    with st.container(horizontal=True):
        for idx, ex in enumerate(EXAMPLE_PROMPTS[:6]):
            if st.button(ex, key=f"nlq_chip_{idx}"):
                res = run_nl_query(ex, username=user["username"], role=user["role"])
                st.session_state.nlq_history.append({"question": ex, "result": res})

prompt = st.chat_input(placeholder="Ask e.g. 'Show me revenue by region' or 'Which product generated the highest profit?'")
if prompt:
    res = run_nl_query(prompt, username=user["username"], role=user["role"])
    st.session_state.nlq_history.append({"question": prompt, "result": res})

# Display conversation history
if not st.session_state.nlq_history:
    render_empty_state(
        "Ready for conversational analytics",
        "Click an example question chip above or type a question in the chat bar below to query the DuckDB warehouse.",
        icon=":material/chat:",
    )
else:
    for idx, turn in enumerate(reversed(st.session_state.nlq_history[-6:])):
        res = turn["result"]
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            badge_col = "green" if res["engine"].startswith("External") else "violet"
            st.badge(res["engine"], icon=":material/smart_toy:", color=badge_col)
            if not res["success"]:
                st.error(res["error"], icon=":material/gpp_bad:")
                if res["sql"]:
                    st.code(res["sql"], language="sql")
                continue

            st.write(res["explanation"])
            df = res["data"]
            if df.empty:
                st.info("Query returned zero rows.")
            else:
                # Auto-chart if >=2 columns and <= 40 rows
                num_cols = df.select_dtypes(include="number").columns.tolist()
                cat_cols = [c for c in df.columns if c not in num_cols]
                if cat_cols and num_cols and res["chart_hint"] in ("bar", "line") and len(df) <= 40:
                    x_col = cat_cols[0]
                    y_col = num_cols[0]
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "dataset": {"source": df},
                            "xAxis": {"type": "category", "axisLabel": {"rotate": 18 if len(df) > 6 else 0}},
                            "yAxis": {"type": "value"},
                            "series": [
                                {
                                    "type": res["chart_hint"],
                                    "smooth": res["chart_hint"] == "line",
                                    "name": y_col.replace("_", " "),
                                    "encode": {"x": x_col, "y": y_col},
                                    "itemStyle": {"color": "#7C3AED"},
                                }
                            ],
                        },
                        height=280,
                        alt=f"Natural language analytics chart for {turn['question']}",
                        key=f"nlq_chart_{idx}",
                    )
                st.dataframe(df, hide_index=True, width="stretch", height=240, alt=f"Query results for {turn['question']}")

            with st.expander("View Validated DuckDB SQL", icon=":material/data_object:"):
                st.code(res["sql"], language="sql")

# SQL Guardrail Verifier Expander (for transparent security testing)
exp_sec = st.expander("Controlled SQL Security Validator (Test Read-Only Guardrails)", icon=":material/security:", on_change="rerun")
if exp_sec.open:
    with exp_sec:
        test_sql = st.text_area(
            "SQL Statement to Validate & Execute",
            value="SELECT region_name, ROUND(SUM(revenue), 2) AS revenue FROM vw_sales_enriched GROUP BY region_name ORDER BY revenue DESC LIMIT 10",
            height=90,
            key="nlq_manual_sql",
        )
        if st.button("Validate & Run SQL", icon=":material/play_arrow:", key="nlq_run_manual_sql"):
            val = validate_read_only_sql(test_sql)
            if not val.valid:
                st.error(f"SQL Security Block: {val.reason}", icon=":material/shield:")
            else:
                st.success(val.reason, icon=":material/verified_user:")
                try:
                    out_df = query_df(val.sanitized_sql)
                    st.dataframe(out_df, hide_index=True, width="stretch", alt="Validated read-only SQL query output")
                except Exception as exc:
                    st.error(f"DuckDB execution error: {exc}")
