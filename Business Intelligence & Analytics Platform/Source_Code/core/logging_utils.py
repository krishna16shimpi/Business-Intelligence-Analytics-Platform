"""Structured CSV audit, GenAI, forecast, and refresh logging utilities."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import AUDIT_LOG_PATH, FORECAST_LOG_PATH, GENAI_LOG_PATH, REFRESH_LOG_PATH

LOG_SCHEMAS: dict[Path, list[str]] = {
    AUDIT_LOG_PATH: ["timestamp", "username", "role", "action", "module", "status", "details"],
    GENAI_LOG_PATH: ["timestamp", "username", "mode", "model", "prompt_summary", "response_summary", "latency_ms"],
    FORECAST_LOG_PATH: ["timestamp", "engine", "horizon_months", "mape_pct", "rmse", "mae", "status"],
    REFRESH_LOG_PATH: ["timestamp", "triggered_by", "rows_sales", "rows_customers", "anomalies_detected", "duration_ms", "status"],
}


def ensure_log_files() -> None:
    """Create log CSV files with headers if missing."""
    for path, cols in LOG_SCHEMAS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(cols)


def _append_row(path: Path, row: dict[str, Any]) -> None:
    ensure_log_files()
    cols = LOG_SCHEMAS[path]
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writerow({c: row.get(c, "") for c in cols})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_audit(username: str, role: str, action: str, module: str, status: str = "SUCCESS", details: str = "") -> None:
    _append_row(
        AUDIT_LOG_PATH,
        {
            "timestamp": _utc_now(),
            "username": username,
            "role": role,
            "action": action,
            "module": module,
            "status": status,
            "details": str(details)[:400],
        },
    )


def log_genai(username: str, mode: str, model: str, prompt_summary: str, response_summary: str, latency_ms: float) -> None:
    _append_row(
        GENAI_LOG_PATH,
        {
            "timestamp": _utc_now(),
            "username": username,
            "mode": mode,
            "model": model,
            "prompt_summary": str(prompt_summary)[:240],
            "response_summary": str(response_summary)[:320],
            "latency_ms": round(float(latency_ms), 2),
        },
    )


def log_forecast(engine: str, horizon_months: int, mape_pct: float, rmse: float, mae: float, status: str = "SUCCESS") -> None:
    _append_row(
        FORECAST_LOG_PATH,
        {
            "timestamp": _utc_now(),
            "engine": engine,
            "horizon_months": int(horizon_months),
            "mape_pct": round(float(mape_pct), 2),
            "rmse": round(float(rmse), 2),
            "mae": round(float(mae), 2),
            "status": status,
        },
    )


def log_refresh(triggered_by: str, rows_sales: int, rows_customers: int, anomalies_detected: int, duration_ms: float, status: str = "SUCCESS") -> None:
    _append_row(
        REFRESH_LOG_PATH,
        {
            "timestamp": _utc_now(),
            "triggered_by": triggered_by,
            "rows_sales": int(rows_sales),
            "rows_customers": int(rows_customers),
            "anomalies_detected": int(anomalies_detected),
            "duration_ms": round(float(duration_ms), 2),
            "status": status,
        },
    )


def read_log_df(path: Path, limit: int = 200) -> pd.DataFrame:
    """Safely read a log CSV file, returning most recent rows first."""
    ensure_log_files()
    try:
        df = pd.read_csv(path)
        if df.empty:
            return df
        return df.iloc[::-1].head(limit).reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=LOG_SCHEMAS.get(path, []))
