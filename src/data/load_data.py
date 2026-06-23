"""Download and load the IEEE-CIS Fraud Detection dataset.

IEEE-CIS provides two CSVs per split: transactions and identity. They are
merged on TransactionID. Identity is sparse — left join keeps every transaction.
"""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_RAW, KAGGLE_COMPETITION, TARGET_COL


def download_kaggle() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    train_tx = DATA_RAW / "train_transaction.csv"
    if train_tx.exists():
        print(f"Dataset already present at {DATA_RAW}")
        return

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except OSError as exc:
        raise SystemExit(
            "Kaggle API not configured. Place kaggle.json at "
            "%USERPROFILE%\\.kaggle\\kaggle.json then retry."
        ) from exc

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {KAGGLE_COMPETITION} ...")
    api.competition_download_files(KAGGLE_COMPETITION, path=str(DATA_RAW))

    zip_path = DATA_RAW / f"{KAGGLE_COMPETITION}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_RAW)
        zip_path.unlink()
    print("Download complete.")


def _maybe_generate_synthetic(tx_path: Path) -> None:
    """If real data is missing and FRAUD_USE_SYNTHETIC=1, materialise a
    synthetic train_transaction.csv. No-op once the file exists."""
    if tx_path.exists():
        return
    if os.environ.get("FRAUD_USE_SYNTHETIC", "0") != "1":
        return
    from src.data.synthetic import generate_synthetic_ieee

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    print("FRAUD_USE_SYNTHETIC=1 -> generating synthetic IEEE-CIS stand-in ...")
    df = generate_synthetic_ieee()
    df.to_csv(tx_path, index=False)
    print(f"Wrote synthetic dataset: {tx_path} ({len(df):,} rows, {df.shape[1]} cols)")


def load_train(sample: int | None = None) -> pd.DataFrame:
    """Load and merge train_transaction + train_identity.

    If `data/raw/train_transaction.csv` is missing and the environment
    variable `FRAUD_USE_SYNTHETIC=1` is set, a synthetic stand-in is
    generated and cached on disk before loading.
    """
    tx_path = DATA_RAW / "train_transaction.csv"
    id_path = DATA_RAW / "train_identity.csv"

    _maybe_generate_synthetic(tx_path)

    if not tx_path.exists():
        raise FileNotFoundError(
            f"{tx_path} not found. Run `python -m src.data.load_data` first, "
            "or set FRAUD_USE_SYNTHETIC=1 to use a synthetic stand-in."
        )

    tx = pd.read_csv(tx_path)
    if id_path.exists():
        idf = pd.read_csv(id_path)
        df = tx.merge(idf, on="TransactionID", how="left")
    else:
        df = tx

    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=42).reset_index(drop=True)

    print(
        f"Loaded {len(df):,} rows, {df.shape[1]} cols, "
        f"fraud rate = {df[TARGET_COL].mean():.4f}"
    )
    return df


if __name__ == "__main__":
    download_kaggle()
    df = load_train(sample=10_000)
    print(df.head())
