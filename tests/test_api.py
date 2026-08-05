"""API tests: /health, /predict, /explain against a tiny stubbed model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.feature_engineering import FeaturePipeline
import src.api.main as main

FEATURES = {"TransactionAmt": 100.0, "ProductCD": "W", "card4": "visa"}


def _write_stub_artifacts(models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "TransactionID": range(50),
            "TransactionAmt": rng.uniform(1, 500, 50),
            "TransactionDT": rng.integers(0, 7 * 86400, 50),
            "ProductCD": rng.choice(["W", "C", "H"], 50),
            "card4": rng.choice(["visa", "mastercard"], 50),
            "isFraud": rng.integers(0, 2, 50),
        }
    )
    fp = FeaturePipeline()
    X, y = fp.fit_transform(df, target="isFraud")
    fp.save(models_dir / "feature_pipeline.joblib")

    model = xgb.XGBClassifier(n_estimators=5, max_depth=2)
    model.fit(X, y)
    model.save_model(str(models_dir / "best_model.json"))


def _reset_globals() -> None:
    main._MODEL = None
    main._PIPELINE = None
    main._EXPLAINER = None


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)
    _write_stub_artifacts(tmp_path)
    _reset_globals()
    with TestClient(main.app) as c:
        yield c
    _reset_globals()


@pytest.fixture
def client_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)
    _reset_globals()
    with TestClient(main.app) as c:
        yield c
    _reset_globals()


def test_health_ready(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_ready": True}


def test_health_not_ready_without_artifacts(client_missing_artifacts):
    r = client_missing_artifacts.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_ready": False}


def test_predict_schema(client):
    r = client.post("/predict", json={"features": FEATURES, "threshold": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {"fraud_probability", "is_fraud", "threshold", "latency_ms"}
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["threshold"] == 0.5
    assert body["is_fraud"] == (body["fraud_probability"] >= 0.5)


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_predict_respects_supplied_threshold(client, threshold):
    r = client.post("/predict", json={"features": FEATURES, "threshold": threshold})
    body = r.json()
    assert body["threshold"] == threshold
    assert body["is_fraud"] == (body["fraud_probability"] >= threshold)


def test_predict_missing_artifacts_returns_503(client_missing_artifacts):
    r = client_missing_artifacts.post("/predict", json={"features": FEATURES, "threshold": 0.5})
    assert r.status_code == 503


def test_explain_schema(client):
    r = client.post("/explain", json={"features": FEATURES, "threshold": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {
        "fraud_probability", "is_fraud", "threshold", "latency_ms",
        "base_value", "top_contributions",
    }
    assert body["is_fraud"] == (body["fraud_probability"] >= 0.5)
    assert 1 <= len(body["top_contributions"]) <= 10
    for contrib in body["top_contributions"]:
        assert set(contrib.keys()) == {"feature", "value", "shap"}
