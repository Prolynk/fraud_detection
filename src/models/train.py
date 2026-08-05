"""Train XGBoost fraud classifier with MLflow experiment tracking.

Runs N configurations, logs params/metrics/artifacts, registers the best model
(by validation AUC) to `models/best_model.json` + pipeline blob.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    MLFLOW_EXPERIMENT,
    MLRUNS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    VALID_SIZE,
)
from src.data.load_data import load_train
from src.features.feature_engineering import FeaturePipeline

logger = logging.getLogger(__name__)


CONFIGS = [
    {
        "name": "baseline",
        "n_estimators": 400,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
    },
    {
        "name": "deeper",
        "n_estimators": 600,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
    },
    {
        "name": "fast-shallow",
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.15,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
    },
    {
        "name": "regularised",
        "n_estimators": 800,
        "max_depth": 7,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.7,
        "min_child_weight": 5,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "name": "wide-trees",
        "n_estimators": 500,
        "max_depth": 10,
        "learning_rate": 0.07,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_weight": 4,
    },
]


def split_raw(df: pd.DataFrame, target: str):
    """Split the raw dataframe (pre-feature-engineering) so the pipeline is
    fit on train only and valid/test stay genuinely held out."""
    df_trv, df_te = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[target], random_state=RANDOM_STATE
    )
    rel_valid = VALID_SIZE / (1 - TEST_SIZE)
    df_tr, df_va = train_test_split(
        df_trv, test_size=rel_valid, stratify=df_trv[target], random_state=RANDOM_STATE
    )
    return df_tr, df_va, df_te


def _transform_split(fp: FeaturePipeline, df: pd.DataFrame, target: str):
    y = df[target].astype("int8")
    X = fp.transform(df.drop(columns=[target]))
    return X, y


def select_threshold(y_va: pd.Series, proba_va: np.ndarray) -> float:
    """Pick the decision threshold that maximizes F1 on the validation fold.

    `scale_pos_weight` shifts the probability scale, so a fixed 0.5 cutoff
    mostly measures miscalibration rather than model quality. Scanning
    thresholds on validation (never on test) picks an operating point that
    reflects the model's actual precision/recall trade-off.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_va, (proba_va >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, pred)),
    }


def train_one(config: dict, X_tr, y_tr, X_va, y_va, X_te, y_te) -> dict:
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    params = {k: v for k, v in config.items() if k != "name"}
    params.update(
        {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "scale_pos_weight": float(pos_weight),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
    )

    with mlflow.start_run(run_name=config["name"]):
        mlflow.log_params(params)
        mlflow.log_param("n_train", len(X_tr))
        mlflow.log_param("n_features", X_tr.shape[1])

        model = xgb.XGBClassifier(**params, early_stopping_rounds=30)
        t0 = time.time()
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        train_secs = time.time() - t0

        proba_va = model.predict_proba(X_va)[:, 1]
        threshold = select_threshold(y_va, proba_va)

        valid_metrics = {f"valid_{k}": v for k, v in evaluate(model, X_va, y_va, threshold).items()}
        test_metrics = {f"test_{k}": v for k, v in evaluate(model, X_te, y_te, threshold).items()}
        mlflow.log_metric("operating_threshold", threshold)
        mlflow.log_metrics({**valid_metrics, **test_metrics, "train_secs": train_secs})

        mlflow.xgboost.log_model(model.get_booster(), artifact_path="model")
        run_id = mlflow.active_run().info.run_id

    return {
        "run_id": run_id,
        "name": config["name"],
        "model": model,
        "threshold": threshold,
        **valid_metrics,
        **test_metrics,
        "train_secs": train_secs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="Limit rows for quick smoke runs")
    parser.add_argument("--configs", nargs="*", default=None,
                        help="Subset of config names to run")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = load_train(sample=args.sample)
    df_tr, df_va, df_te = split_raw(df, TARGET_COL)
    del df  # the three splits are independent copies; the original is dead weight

    fp = FeaturePipeline()
    X_tr, y_tr = fp.fit_transform(df_tr, target=TARGET_COL)
    del df_tr
    X_va, y_va = _transform_split(fp, df_va, TARGET_COL)
    del df_va
    X_te, y_te = _transform_split(fp, df_te, TARGET_COL)
    del df_te
    logger.info("Feature matrix: %s, fraud rate = %.4f", X_tr.shape, y_tr.mean())
    logger.info("Splits — train %s  valid %s  test %s", f"{len(X_tr):,}", f"{len(X_va):,}", f"{len(X_te):,}")

    configs = CONFIGS
    if args.configs:
        configs = [c for c in CONFIGS if c["name"] in args.configs]

    results = []
    for cfg in configs:
        logger.info("=== Training %s ===", cfg["name"])
        results.append(train_one(cfg, X_tr, y_tr, X_va, y_va, X_te, y_te))

    results_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "model"} for r in results]
    ).sort_values("valid_auc", ascending=False)
    logger.info("Results:\n%s", results_df.to_string(index=False))

    best = max(results, key=lambda r: r["valid_auc"])
    logger.info(
        "Best: %s  valid_auc=%.4f  test_auc=%.4f  threshold=%.2f",
        best["name"], best["valid_auc"], best["test_auc"], best["threshold"],
    )

    best["model"].save_model(str(MODELS_DIR / "best_model.json"))
    fp.save(MODELS_DIR / "feature_pipeline.joblib")
    with open(MODELS_DIR / "best_meta.json", "w") as f:
        json.dump(
            {
                "name": best["name"],
                "run_id": best["run_id"],
                "valid_auc": best["valid_auc"],
                "test_auc": best["test_auc"],
                "test_pr_auc": best["test_pr_auc"],
                "test_f1": best["test_f1"],
                "operating_threshold": best["threshold"],
                "feature_names": fp.feature_names,
            },
            f,
            indent=2,
        )
    logger.info("Saved best model + pipeline to %s", MODELS_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
