"""Sanity tests for feature pipeline and API."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.feature_engineering import FeaturePipeline


def _synthetic_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "TransactionID": range(n),
            "TransactionAmt": rng.uniform(1, 1000, n),
            "TransactionDT": rng.integers(0, 7 * 86400, n),
            "ProductCD": rng.choice(["W", "C", "H", "S", "R"], n),
            "card4": rng.choice(["visa", "mastercard", "amex", None], n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
            "isFraud": rng.integers(0, 2, n),
        }
    )


def test_fit_transform_shapes():
    df = _synthetic_df()
    fp = FeaturePipeline()
    X, y = fp.fit_transform(df, target="isFraud")
    assert len(X) == len(y) == len(df)
    assert "TransactionID" not in X.columns
    assert "tx_hour" in X.columns
    assert X.select_dtypes(include="object").shape[1] == 0


def test_transform_handles_new_categories():
    df = _synthetic_df()
    fp = FeaturePipeline()
    fp.fit_transform(df, target="isFraud")

    new = df.iloc[:5].copy()
    new["ProductCD"] = "UNSEEN_CATEGORY"
    out = fp.transform(new.drop(columns=["isFraud"]))
    assert out.shape == (5, len(fp.feature_names))
    assert out["ProductCD"].notna().all()


def test_transform_preserves_feature_order():
    df = _synthetic_df()
    fp = FeaturePipeline()
    fp.fit_transform(df, target="isFraud")
    out = fp.transform(df.drop(columns=["isFraud"]))
    assert list(out.columns) == fp.feature_names
