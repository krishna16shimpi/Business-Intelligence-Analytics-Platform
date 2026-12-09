"""ML Predictive Pipelines: Customer Churn, Purchase Propensity, and LTV Regression."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.config import RANDOM_SEED
from core.database import query_df

try:
    from xgboost import XGBClassifier, XGBRegressor

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


FEATURE_COLUMNS_NUM = [
    "recency_days",
    "total_orders",
    "total_units",
    "total_revenue",
    "aov",
    "purchase_frequency",
    "avg_discount_pct",
    "support_tickets",
    "nps_score",
    "days_since_last_login",
    "contract_months",
]
FEATURE_COLUMNS_CAT = ["segment", "region_name", "channel_name"]
ALL_ML_FEATURES = FEATURE_COLUMNS_NUM + FEATURE_COLUMNS_CAT


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_COLUMNS_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURE_COLUMNS_CAT),
        ]
    )


def _categorize_risk(prob: float) -> str:
    if prob >= 0.70:
        return "Critical"
    if prob >= 0.50:
        return "High"
    if prob >= 0.30:
        return "Medium"
    return "Low"


def _suggest_retention_action(row: pd.Series) -> str:
    actions: list[str] = []
    if row["days_since_last_login"] > 45:
        actions.append("Executive QBR & adoption re-onboarding")
    if row["support_tickets"] >= 4:
        actions.append("Priority TAM escalation for open tickets")
    if row["nps_score"] <= 5:
        actions.append("CSAT recovery outreach + service credit")
    if row["recency_days"] > 90:
        actions.append("Targeted 15% renewal incentive offer")
    if not actions:
        actions.append("Proactive loyalty check-in & upsell review")
    return " | ".join(actions[:2])


def train_and_score_customer_models() -> dict[str, Any]:
    """Train & evaluate Churn, Purchase Propensity, and LTV models with real splits."""
    df = query_df("SELECT * FROM vw_customer_360 ORDER BY customer_id")
    X = df[ALL_ML_FEATURES].copy()
    y_churn = df["churn_flag"].astype(int).values
    y_prop = df["repeat_purchase_flag"].astype(int).values
    y_ltv = df["ltv"].astype(float).values

    # Stratified split for churn classification
    X_train, X_test, yc_train, yc_test, yp_train, yp_test, yl_train, yl_test = train_test_split(
        X, y_churn, y_prop, y_ltv, test_size=0.25, random_state=RANDOM_SEED, stratify=y_churn
    )

    # 1. Benchmark multiple classifiers on Churn for honest model comparison
    pos_rate = float(np.mean(yc_train))
    scale_pos = (1.0 - pos_rate) / max(pos_rate, 0.05)

    candidate_models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=8, class_weight="balanced", random_state=RANDOM_SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.06, max_depth=4, random_state=RANDOM_SEED),
    }
    if XGBOOST_AVAILABLE:
        candidate_models["XGBoost"] = XGBClassifier(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
        )

    comparison_rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    roc_curves: dict[str, dict[str, list[float]]] = {}
    cms: dict[str, list[list[int]]] = {}

    for model_name, est in candidate_models.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("clf", est)])
        pipe.fit(X_train, yc_train)
        prob_test = pipe.predict_proba(X_test)[:, 1]
        pred_test = (prob_test >= 0.50).astype(int)

        acc = accuracy_score(yc_test, pred_test)
        prec = precision_score(yc_test, pred_test, zero_division=0)
        rec = recall_score(yc_test, pred_test, zero_division=0)
        f1 = f1_score(yc_test, pred_test, zero_division=0)
        auc = roc_auc_score(yc_test, prob_test)
        fpr, tpr, _ = roc_curve(yc_test, prob_test)

        comparison_rows.append(
            {
                "Model": model_name,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1 Score": round(float(f1), 4),
                "ROC-AUC": round(float(auc), 4),
            }
        )
        fitted_pipelines[model_name] = pipe
        roc_curves[model_name] = {"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(x), 4) for x in tpr]}
        cms[model_name] = confusion_matrix(yc_test, pred_test).tolist()

    comp_df = pd.DataFrame(comparison_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    primary_churn_name = "XGBoost" if "XGBoost" in fitted_pipelines else str(comp_df.iloc[0]["Model"])
    churn_pipe = fitted_pipelines[primary_churn_name]

    # 2. Purchase Propensity Classifier
    prop_est = (
        XGBClassifier(
            n_estimators=160,
            learning_rate=0.06,
            max_depth=4,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
        )
        if XGBOOST_AVAILABLE
        else GradientBoostingClassifier(n_estimators=140, learning_rate=0.06, max_depth=4, random_state=RANDOM_SEED)
    )
    prop_pipe = Pipeline([("prep", _build_preprocessor()), ("clf", prop_est)])
    prop_pipe.fit(X_train, yp_train)
    prop_prob_test = prop_pipe.predict_proba(X_test)[:, 1]
    prop_pred_test = (prop_prob_test >= 0.50).astype(int)
    prop_metrics = {
        "engine": "XGBoost Classifier" if XGBOOST_AVAILABLE else "GradientBoosting Classifier",
        "accuracy": round(float(accuracy_score(yp_test, prop_pred_test)), 4),
        "f1": round(float(f1_score(yp_test, prop_pred_test, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yp_test, prop_prob_test)), 4),
    }

    # 3. Customer Lifetime Value Regressor
    ltv_est = (
        XGBRegressor(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.85,
            random_state=RANDOM_SEED,
        )
        if XGBOOST_AVAILABLE
        else HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, max_depth=5, random_state=RANDOM_SEED)
    )
    ltv_pipe = Pipeline([("prep", _build_preprocessor()), ("reg", ltv_est)])
    ltv_pipe.fit(X_train, yl_train)
    ltv_pred_test = np.maximum(0.0, ltv_pipe.predict(X_test))
    ltv_metrics = {
        "engine": "XGBoost Regressor" if XGBOOST_AVAILABLE else "HistGradientBoosting Regressor",
        "mae": round(float(mean_absolute_error(yl_test, ltv_pred_test)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(yl_test, ltv_pred_test))), 2),
        "r2": round(float(r2_score(yl_test, ltv_pred_test)), 4),
    }

    # Score all customers
    scored = df.copy()
    scored["churn_probability"] = np.round(churn_pipe.predict_proba(X)[:, 1], 4)
    scored["risk_score"] = np.round(scored["churn_probability"] * 100.0, 1)
    scored["risk_category"] = scored["churn_probability"].apply(_categorize_risk)
    scored["purchase_propensity"] = np.round(prop_pipe.predict_proba(X)[:, 1], 4)
    scored["predicted_ltv"] = np.round(np.maximum(0.0, ltv_pipe.predict(X)), 2)
    scored["retention_action"] = scored.apply(_suggest_retention_action, axis=1)

    return {
        "xgboost_available": XGBOOST_AVAILABLE,
        "primary_churn_engine": primary_churn_name,
        "churn_comparison": comp_df,
        "churn_roc_curves": roc_curves,
        "churn_confusion_matrices": cms,
        "propensity_metrics": prop_metrics,
        "ltv_metrics": ltv_metrics,
        "churn_pipeline": churn_pipe,
        "propensity_pipeline": prop_pipe,
        "ltv_pipeline": ltv_pipe,
        "scored_customers": scored,
        "X_all": X,
        "X_test": X_test,
        "y_churn_test": yc_test,
    }
