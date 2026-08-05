"""FastAPI scoring endpoint for the fraud detection model.

Endpoints:
  GET  /health        — readiness probe
  POST /predict       — probability of fraud + binary decision
  POST /explain       — prediction + top SHAP contributions
"""
from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import MODELS_DIR
from src.features.feature_engineering import FeaturePipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class Transaction(BaseModel):
    """Free-form transaction features. Keys match training column names.

    Unknown keys are ignored; missing keys become NaN (XGBoost handles them).
    """

    features: dict[str, Any] = Field(
        ...,
        json_schema_extra={
            "example": {
                "TransactionAmt": 125.50,
                "ProductCD": "W",
                "card4": "visa",
                "P_emaildomain": "gmail.com",
            }
        },
    )
    threshold: float = 0.5


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    latency_ms: float


class ExplainResponse(PredictionResponse):
    base_value: float
    top_contributions: list[dict]


_MODEL: xgb.Booster | None = None
_PIPELINE: FeaturePipeline | None = None
_EXPLAINER = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load_artifacts()
        logger.info("Model + pipeline loaded.")
    except HTTPException as exc:
        logger.warning("Startup warning: %s", exc.detail)
    yield


app = FastAPI(title="Fraud Detection API", version="0.1.0", lifespan=lifespan)


def _load_artifacts() -> None:
    global _MODEL, _PIPELINE
    model_path = MODELS_DIR / "best_model.json"
    pipeline_path = MODELS_DIR / "feature_pipeline.joblib"
    if not model_path.exists() or not pipeline_path.exists():
        raise HTTPException(503, "Model artifacts missing — run training first.")
    if _MODEL is None:
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        _MODEL = booster
    if _PIPELINE is None:
        _PIPELINE = FeaturePipeline.load(pipeline_path)


def _vectorize(features: dict) -> pd.DataFrame:
    if _PIPELINE is None:
        raise HTTPException(503, "Model artifacts missing — run training first.")
    row = pd.DataFrame([features])
    return _PIPELINE.transform(row)


def _predict_proba(X: pd.DataFrame) -> float:
    dmat = xgb.DMatrix(X)
    return float(_MODEL.predict(dmat)[0])


@app.get("/health")
def health() -> dict:
    ready = _MODEL is not None and _PIPELINE is not None
    return {"status": "ok", "model_ready": ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: Transaction) -> PredictionResponse:
    t0 = time.perf_counter()
    X = _vectorize(tx.features)
    proba = _predict_proba(X)
    latency_ms = (time.perf_counter() - t0) * 1000
    return PredictionResponse(
        fraud_probability=proba,
        is_fraud=proba >= tx.threshold,
        threshold=tx.threshold,
        latency_ms=latency_ms,
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(tx: Transaction) -> ExplainResponse:
    global _EXPLAINER
    import shap

    t0 = time.perf_counter()
    X = _vectorize(tx.features)
    proba = _predict_proba(X)
    if _EXPLAINER is None:
        _EXPLAINER = shap.TreeExplainer(_MODEL)
    sv_raw = _EXPLAINER.shap_values(X)
    sv = sv_raw.values if hasattr(sv_raw, "values") else sv_raw
    if isinstance(sv, list):
        sv = sv[-1]
    sv = sv[0]
    order = np.argsort(np.abs(sv))[::-1][:10]
    contributions = []
    for i in order:
        val = X.iloc[0, i]
        contributions.append(
            {
                "feature": _PIPELINE.feature_names[i],
                "value": None if val != val else float(val),
                "shap": float(sv[i]),
            }
        )
    latency_ms = (time.perf_counter() - t0) * 1000
    return ExplainResponse(
        fraud_probability=proba,
        is_fraud=proba >= tx.threshold,
        threshold=tx.threshold,
        latency_ms=latency_ms,
        base_value=float(np.ravel(_EXPLAINER.expected_value)[0]),
        top_contributions=contributions,
    )
