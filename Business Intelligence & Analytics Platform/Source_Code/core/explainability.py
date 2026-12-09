"""Model Explainability Engine using SHAP TreeExplainer (with transparent fallback)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    import shap  # type: ignore

    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


def compute_churn_explanations(
    churn_pipeline: Any,
    X_all: pd.DataFrame,
    customer_ids: pd.Series,
    top_n_global: int = 12,
) -> dict[str, Any]:
    """Compute real SHAP values (or tree feature importances fallback; never fabricated)."""
    prep = churn_pipeline.named_steps["prep"]
    clf = churn_pipeline.named_steps["clf"]

    X_trans = prep.transform(X_all)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    try:
        raw_names = prep.get_feature_names_out()
        feature_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_trans.shape[1])]

    shap_values_2d: np.ndarray | None = None
    engine_label = "Tree Feature Importance Fallback (SHAP unavailable)"

    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(clf)
            raw_shap = explainer.shap_values(X_trans)
            if isinstance(raw_shap, list):
                shap_values_2d = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
            elif getattr(raw_shap, "ndim", 2) == 3:
                shap_values_2d = np.asarray(raw_shap[:, :, 1], dtype=float)
            else:
                shap_values_2d = np.asarray(raw_shap, dtype=float)
            engine_label = f"SHAP TreeExplainer ({type(clf).__name__})"
        except Exception:
            shap_values_2d = None

    if shap_values_2d is not None:
        mean_abs = np.mean(np.abs(shap_values_2d), axis=0)
        global_df = (
            pd.DataFrame({"feature": feature_names, "importance": np.round(mean_abs, 4)})
            .sort_values("importance", ascending=False)
            .head(top_n_global)
            .reset_index(drop=True)
        )
        return {
            "shap_used": True,
            "engine": engine_label,
            "feature_names": feature_names,
            "shap_matrix": shap_values_2d,
            "X_transformed": X_trans,
            "global_importance": global_df,
            "customer_id_to_idx": {cid: idx for idx, cid in enumerate(customer_ids)},
        }

    # Genuine fallback: model feature_importances_ or |coef_| (never fabricated SHAP)
    if hasattr(clf, "feature_importances_"):
        imps = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        imps = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        imps = np.zeros(len(feature_names))

    global_df = (
        pd.DataFrame({"feature": feature_names, "importance": np.round(imps, 4)})
        .sort_values("importance", ascending=False)
        .head(top_n_global)
        .reset_index(drop=True)
    )
    return {
        "shap_used": False,
        "engine": engine_label,
        "feature_names": feature_names,
        "shap_matrix": None,
        "X_transformed": X_trans,
        "global_importance": global_df,
        "customer_id_to_idx": {cid: idx for idx, cid in enumerate(customer_ids)},
    }


def get_customer_top_factors(
    explain_bundle: dict[str, Any],
    customer_id: str,
    X_all: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return top-5 influencing features for an individual customer."""
    idx_map = explain_bundle["customer_id_to_idx"]
    idx = idx_map.get(customer_id, 0)
    feature_names = explain_bundle["feature_names"]
    shap_mat = explain_bundle["shap_matrix"]

    if shap_mat is not None:
        row_vals = shap_mat[idx]
        x_row = explain_bundle["X_transformed"][idx]
        df = pd.DataFrame(
            {
                "Feature": feature_names,
                "SHAP Impact (log-odds)": np.round(row_vals, 4),
                "Abs Impact": np.round(np.abs(row_vals), 4),
                "Scaled Value": np.round(x_row, 2),
                "Direction": ["Increases Risk" if v > 0 else "Reduces Risk" for v in row_vals],
            }
        )
        return df.sort_values("Abs Impact", ascending=False).head(top_k).reset_index(drop=True)

    # Fallback: show customer raw values alongside global importance
    g_df = explain_bundle["global_importance"].head(top_k).copy()
    row_raw = X_all.iloc[idx].to_dict()
    g_df["Customer Value"] = [row_raw.get(f, "—") for f in g_df["feature"]]
    g_df.rename(columns={"feature": "Feature", "importance": "Global Weight"}, inplace=True)
    return g_df
