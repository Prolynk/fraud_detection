"""Feature engineering for IEEE-CIS.

XGBoost handles NaN natively, so we keep missing-as-NaN for numerics and
label-encode categoricals with a sentinel value for unseen categories.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


CATEGORICAL_COLS = [
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "DeviceInfo",
] + [f"id_{i:02d}" for i in range(12, 39)]

DROP_COLS = ["TransactionID"]


@dataclass
class FeaturePipeline:
    cat_maps: dict[str, dict] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "TransactionDT" in df.columns:
            seconds_per_day = 60 * 60 * 24
            df["tx_hour"] = (df["TransactionDT"] / 3600) % 24
            df["tx_day"] = (df["TransactionDT"] / seconds_per_day) % 7
        return df

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        cats = [c for c in CATEGORICAL_COLS if c in df.columns]
        for col in cats:
            series = df[col].astype(str).where(df[col].notna(), "__NA__")
            if fit:
                uniques = series.unique().tolist()
                mapping = {v: i for i, v in enumerate(uniques)}
                self.cat_maps[col] = mapping
            mapping = self.cat_maps.get(col, {})
            unknown = len(mapping)
            df[col] = series.map(mapping).fillna(unknown).astype("int32")
        return df

    def fit_transform(self, df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
        y = df[target].astype("int8")
        X = df.drop(columns=[target] + [c for c in DROP_COLS if c in df.columns])
        X = self._add_time_features(X)
        X = self._encode_categoricals(X, fit=True)
        X = X.select_dtypes(include=[np.number])
        self.feature_names = X.columns.tolist()
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        drop = [c for c in DROP_COLS + ["isFraud"] if c in df.columns]
        X = df.drop(columns=drop, errors="ignore")
        X = self._add_time_features(X)
        X = self._encode_categoricals(X, fit=False)
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            X = pd.concat(
                [X, pd.DataFrame(np.nan, index=X.index, columns=missing)], axis=1
            )
        return X[self.feature_names]

    def save(self, path: Path) -> None:
        joblib.dump({"cat_maps": self.cat_maps, "feature_names": self.feature_names}, path)

    @classmethod
    def load(cls, path: Path) -> "FeaturePipeline":
        blob = joblib.load(path)
        fp = cls()
        fp.cat_maps = blob["cat_maps"]
        fp.feature_names = blob["feature_names"]
        return fp
