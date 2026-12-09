"""Revenue & Demand Forecasting Engine (Prophet with Fourier-Ridge ML fallback)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from core.database import query_df
from core.logging_utils import log_forecast

try:
    from prophet import Prophet  # type: ignore

    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False


def _build_fourier_features(dates: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    t = (dates - origin).dt.days.values.astype(float)
    t_norm = t / 365.25
    dow = dates.dt.day_of_week.values
    feats = [
        t_norm,
        np.sqrt(np.maximum(t_norm, 0.0)),
    ]
    # Yearly harmonics (k=1..3)
    for k in (1, 2, 3):
        feats.append(np.sin(2.0 * np.pi * k * t / 365.25))
        feats.append(np.cos(2.0 * np.pi * k * t / 365.25))
    # Weekly harmonics (k=1..2) + weekend indicator
    for k in (1, 2):
        feats.append(np.sin(2.0 * np.pi * k * t / 7.0))
        feats.append(np.cos(2.0 * np.pi * k * t / 7.0))
    feats.append((dow >= 5).astype(float))
    return np.column_stack(feats)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-6
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0) if mask.any() else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 0.0
    return {"mape_pct": round(mape, 2), "mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4)}


def run_forecast(
    target: str = "revenue",
    horizon_months: int = 6,
    region_filter: str | None = None,
    prefer_prophet: bool = True,
) -> dict[str, Any]:
    """Train and evaluate daily revenue or demand forecast with 6-month horizon & intervals."""
    t0 = time.perf_counter()
    horizon_days = int(horizon_months) * 30
    target_col = "revenue" if target == "revenue" else "units"

    where_sql = ""
    params: list[Any] = []
    if region_filter and region_filter != "All Regions":
        where_sql = "WHERE region_name = ?"
        params = [region_filter]

    daily_df = query_df(
        f"""
        SELECT
            CAST(date AS DATE) AS ds,
            SUM({target_col}) AS y
        FROM vw_sales_enriched
        {where_sql}
        GROUP BY CAST(date AS DATE)
        ORDER BY ds
        """,
        params or None,
    )
    daily_df["ds"] = pd.to_datetime(daily_df["ds"])
    daily_df = daily_df.sort_values("ds").reset_index(drop=True)

    # Winsorize extreme injected anomaly spikes slightly during seasonality fit so intervals stay clean
    q_low, q_high = daily_df["y"].quantile([0.01, 0.99])
    y_fit_series = daily_df["y"].clip(lower=q_low, upper=q_high)

    # Chronological holdout (last 60 days) for honest out-of-sample evaluation
    eval_days = min(60, max(30, len(daily_df) // 8))
    train_df = daily_df.iloc[:-eval_days].copy()
    test_df = daily_df.iloc[-eval_days:].copy()

    used_engine = "Fourier-Ridge Seasonal ML Forecaster (Local Fallback)"
    prophet_fallback_reason = "Prophet package not installed in local environment"

    if prefer_prophet and PROPHET_AVAILABLE:
        try:
            m_eval = Prophet(weekly_seasonality=True, yearly_seasonality=True, interval_width=0.80)
            m_eval.fit(pd.DataFrame({"ds": train_df["ds"], "y": y_fit_series.iloc[:-eval_days]}))
            eval_fc = m_eval.predict(test_df[["ds"]])
            eval_metrics = _compute_metrics(test_df["y"].values, eval_fc["yhat"].values)

            m_full = Prophet(weekly_seasonality=True, yearly_seasonality=True, interval_width=0.80)
            m_full.fit(pd.DataFrame({"ds": daily_df["ds"], "y": y_fit_series}))
            future = m_full.make_future_dataframe(periods=horizon_days)
            fc_full = m_full.predict(future)

            fc_df = pd.DataFrame(
                {
                    "date": fc_full["ds"],
                    "predicted": np.maximum(0.0, fc_full["yhat"].values),
                    "lower_80": np.maximum(0.0, fc_full["yhat_lower"].values),
                    "upper_80": np.maximum(0.0, fc_full["yhat_upper"].values),
                }
            )
            fc_df["lower_95"] = np.maximum(0.0, fc_df["predicted"] - 1.53 * (fc_df["predicted"] - fc_df["lower_80"]))
            fc_df["upper_95"] = fc_df["predicted"] + 1.53 * (fc_df["upper_80"] - fc_df["predicted"])
            used_engine = "Facebook Prophet (Additive Weekly + Yearly Seasonality)"
            prophet_fallback_reason = ""
        except Exception as exc:
            prophet_fallback_reason = f"Prophet runtime error ({exc}); using Fourier-Ridge fallback"

    if used_engine.startswith("Fourier-Ridge"):
        origin = daily_df["ds"].min()
        X_train = _build_fourier_features(train_df["ds"], origin)
        y_train = y_fit_series.iloc[:-eval_days].values
        X_test = _build_fourier_features(test_df["ds"], origin)

        model_eval = Ridge(alpha=2.5)
        model_eval.fit(X_train, y_train)
        test_pred = np.maximum(0.0, model_eval.predict(X_test))
        eval_metrics = _compute_metrics(test_df["y"].values, test_pred)

        # Fit on full 24-month history
        X_full = _build_fourier_features(daily_df["ds"], origin)
        model_full = Ridge(alpha=2.5)
        model_full.fit(X_full, y_fit_series.values)
        hist_pred = np.maximum(0.0, model_full.predict(X_full))

        residuals = y_fit_series.values - hist_pred
        resid_std = float(np.std(residuals))

        future_dates = pd.date_range(
            start=daily_df["ds"].max() + pd.Timedelta(days=1),
            periods=horizon_days,
            freq="D",
        )
        all_dates = pd.concat([daily_df["ds"], pd.Series(future_dates)], ignore_index=True)
        X_all = _build_fourier_features(all_dates, origin)
        all_pred = np.maximum(0.0, model_full.predict(X_all))

        # Expanding horizon uncertainty factor beyond history end
        n_hist = len(daily_df)
        horizon_step = np.zeros(len(all_dates))
        horizon_step[n_hist:] = np.sqrt(1.0 + np.arange(1, horizon_days + 1) / 90.0) - 1.0
        sigma = resid_std * (1.0 + 0.55 * horizon_step)

        fc_df = pd.DataFrame(
            {
                "date": all_dates,
                "predicted": np.round(all_pred, 2),
                "lower_80": np.round(np.maximum(0.0, all_pred - 1.2816 * sigma), 2),
                "upper_80": np.round(all_pred + 1.2816 * sigma, 2),
                "lower_95": np.round(np.maximum(0.0, all_pred - 1.96 * sigma), 2),
                "upper_95": np.round(all_pred + 1.96 * sigma, 2),
            }
        )

    # Merge historical actuals
    merged = fc_df.merge(daily_df.rename(columns={"ds": "date", "y": "actual"}), on="date", how="left")
    merged["is_forecast"] = merged["actual"].isna()
    merged["year_month"] = merged["date"].dt.strftime("%Y-%m")

    # Compute weekly and yearly seasonality profile from historical residuals/means
    hist_only = merged[~merged["is_forecast"]].copy()
    hist_only["dow"] = hist_only["date"].dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekly_profile = (
        hist_only.groupby("dow", as_index=False)["actual"]
        .mean()
        .assign(order=lambda d: d["dow"].map({k: i for i, k in enumerate(dow_order)}))
        .sort_values("order")
        .drop(columns=["order"])
    )
    weekly_mean = weekly_profile["actual"].mean()
    weekly_profile["seasonal_index"] = (weekly_profile["actual"] / (weekly_mean if weekly_mean else 1.0)).round(3)

    hist_only["month_num"] = hist_only["date"].dt.month
    hist_only["month_name"] = hist_only["date"].dt.strftime("%b")
    yearly_profile = (
        hist_only.groupby(["month_num", "month_name"], as_index=False)["actual"]
        .mean()
        .sort_values("month_num")
    )
    yearly_mean = yearly_profile["actual"].mean()
    yearly_profile["seasonal_index"] = (yearly_profile["actual"] / (yearly_mean if yearly_mean else 1.0)).round(3)

    # Monthly aggregation for clean executive consumption
    monthly_df = (
        merged.groupby("year_month", as_index=False)
        .agg(
            actual=("actual", "sum"),
            predicted=("predicted", "sum"),
            lower_80=("lower_80", "sum"),
            upper_80=("upper_80", "sum"),
            lower_95=("lower_95", "sum"),
            upper_95=("upper_95", "sum"),
            is_forecast=("is_forecast", "all"),
        )
        .sort_values("year_month")
    )
    # Keep actual as NaN for pure future forecast months
    monthly_df.loc[monthly_df["is_forecast"], "actual"] = np.nan

    # Holdout comparison frame
    eval_frame = test_df.rename(columns={"ds": "date", "y": "actual"}).merge(
        merged[["date", "predicted"]], on="date", how="left"
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    log_forecast(
        engine=used_engine,
        horizon_months=horizon_months,
        mape_pct=eval_metrics["mape_pct"],
        rmse=eval_metrics["rmse"],
        mae=eval_metrics["mae"],
        status="SUCCESS",
    )

    future_only = merged[merged["is_forecast"]]
    return {
        "engine": used_engine,
        "prophet_available": PROPHET_AVAILABLE,
        "fallback_note": prophet_fallback_reason,
        "target": target_col,
        "horizon_months": horizon_months,
        "metrics": eval_metrics,
        "daily_df": merged,
        "monthly_df": monthly_df,
        "eval_df": eval_frame,
        "weekly_seasonality": weekly_profile,
        "yearly_seasonality": yearly_profile,
        "forecast_total": float(future_only["predicted"].sum()),
        "forecast_lower_80": float(future_only["lower_80"].sum()),
        "forecast_upper_80": float(future_only["upper_80"].sum()),
        "latency_ms": round(elapsed_ms, 1),
    }
