"""Global + local SHAP explanations for the trained XGBoost model.

Outputs:
  reports/shap_summary.png   — top-feature beeswarm
  reports/shap_bar.png       — mean |SHAP| bar chart
  reports/top_features.json  — ranked behavioral fraud signals
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import MODELS_DIR, REPORTS_DIR, TARGET_COL
from src.data.load_data import load_train
from src.features.feature_engineering import FeaturePipeline

logger = logging.getLogger(__name__)


def explain(sample_size: int = 5000, top_k: int = 20) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model = xgb.Booster()
    model.load_model(str(MODELS_DIR / "best_model.json"))
    fp = FeaturePipeline.load(MODELS_DIR / "feature_pipeline.joblib")

    df = load_train(sample=sample_size * 4)
    y = df[TARGET_COL]
    X = fp.transform(df.drop(columns=[TARGET_COL]))

    fraud_idx = y[y == 1].index[: sample_size // 2]
    nonfraud_idx = y[y == 0].sample(
        n=min(sample_size // 2, (y == 0).sum()), random_state=42
    ).index
    sample = X.loc[fraud_idx.union(nonfraud_idx)]

    explainer = shap.TreeExplainer(model)
    sv_raw = explainer.shap_values(sample)
    shap_values = sv_raw.values if hasattr(sv_raw, "values") else sv_raw
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    top = [
        {"feature": fp.feature_names[i], "mean_abs_shap": float(mean_abs[i])}
        for i in order
    ]
    with open(REPORTS_DIR / "top_features.json", "w") as f:
        json.dump(top, f, indent=2)
    logger.info("Top %d fraud signals:", top_k)
    for row in top:
        logger.info("  %-30s  %.4f", row["feature"], row["mean_abs_shap"])

    plt.figure()
    shap.summary_plot(shap_values, sample, max_display=top_k, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, sample, plot_type="bar",
                      max_display=top_k, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_bar.png", dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP plots to %s", REPORTS_DIR)


def explain_one(features: dict) -> dict:
    """Per-prediction explanation used by the API."""
    model = xgb.Booster()
    model.load_model(str(MODELS_DIR / "best_model.json"))
    fp = FeaturePipeline.load(MODELS_DIR / "feature_pipeline.joblib")

    import pandas as pd
    row = pd.DataFrame([features])
    X = fp.transform(row)
    explainer = shap.TreeExplainer(model)
    sv_raw = explainer.shap_values(X)
    sv_arr = sv_raw.values if hasattr(sv_raw, "values") else sv_raw
    if isinstance(sv_arr, list):
        sv_arr = sv_arr[-1]
    sv = sv_arr[0]

    order = np.argsort(np.abs(sv))[::-1][:10]
    return {
        "base_value": float(np.ravel(explainer.expected_value)[0]),
        "top_contributions": [
            {
                "feature": fp.feature_names[i],
                "value": (None if X.iloc[0, i] != X.iloc[0, i] else float(X.iloc[0, i])),
                "shap": float(sv[i]),
            }
            for i in order
        ],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    explain()
