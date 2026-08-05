"""Synthetic IEEE-CIS-shaped data for offline demos.

Produces a DataFrame whose columns, dtypes, and missingness roughly match the
real competition data. Fraud rows are perturbed on a handful of features so
XGBoost can learn a non-trivial but separable signal (target AUC ~0.85-0.95).

This is **not** meant to be statistically faithful — it's a stand-in so the
full pipeline (load -> features -> train -> evaluate) runs end-to-end when
the real CSVs aren't available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


PRODUCT_CDS = ["W", "C", "H", "S", "R"]
CARD4 = ["visa", "mastercard", "american express", "discover"]
CARD6 = ["debit", "credit", "charge card", "debit or credit"]
EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com",
    "outlook.com", "icloud.com", "comcast.net", "msn.com", "live.com",
    "protonmail.com", "mail.com",
]
M_VALUES = ["T", "F"]
DEVICE_TYPES = ["desktop", "mobile"]
DEVICE_INFOS = [
    "Windows", "iOS Device", "MacOS", "Trident/7.0", "SAMSUNG",
    "rv:11.0", "Android 7.0", "Android", "Other",
]
# A few representative id_* string columns (rest are numeric)
ID_STR_COLS = {"id_12", "id_15", "id_16", "id_23", "id_27", "id_28",
               "id_29", "id_30", "id_31", "id_33", "id_34", "id_35",
               "id_36", "id_37", "id_38"}
ID_30_VALUES = ["Windows 10", "iOS 11.2.1", "Mac OS X 10_11_6", "Android 7.0",
                "Windows 7", "Linux", "iOS 11.2.5", "Other"]
ID_31_VALUES = ["chrome 63.0", "mobile safari 11.0", "safari generic",
                "firefox 57.0", "edge 16.0", "ie 11.0 for desktop", "samsung browser 6.2"]
ID_33_VALUES = ["1920x1080", "1366x768", "1334x750", "2208x1242", "1280x720",
                "2436x1125", "1440x900"]


def _inject_nans(arr: np.ndarray, rate: float, rng: np.random.Generator,
                 dtype: str = "float32") -> np.ndarray:
    """Randomly replace ~rate of entries with NaN; returns float array."""
    out = arr.astype(dtype, copy=True)
    if rate <= 0:
        return out
    mask = rng.random(out.shape) < rate
    out[mask] = np.nan
    return out


def _choice_with_nan(values, n, rng, nan_rate=0.0, p=None):
    arr = rng.choice(values, size=n, p=p)
    if nan_rate > 0:
        mask = rng.random(n) < nan_rate
        arr = arr.astype(object)
        arr[mask] = np.nan
    return arr


def generate_synthetic_ieee(n_rows: int = 590_000,
                            fraud_rate: float = 0.035,
                            seed: int = 42) -> pd.DataFrame:
    """Build a schema-compatible IEEE-CIS stand-in.

    Returns a DataFrame with ~130 columns matching the names/dtypes used by
    `src/features/feature_engineering.py`. Fraud rows have shifted means on
    TransactionAmt, a subset of C*/D*/V* features, and a couple of categoricals
    so the target is learnable.
    """
    rng = np.random.default_rng(seed)
    n = int(n_rows)

    # ---------- target ----------
    is_fraud = (rng.random(n) < fraud_rate).astype(np.int8)
    fraud_mask = is_fraud == 1

    data: dict[str, np.ndarray] = {}
    data["TransactionID"] = np.arange(2_987_000, 2_987_000 + n, dtype=np.int64)

    # ---------- TransactionDT (seconds since arbitrary epoch) ----------
    # Spans ~6 months like the real data
    data["TransactionDT"] = rng.integers(86_400, 86_400 + 182 * 86_400, size=n).astype(np.int32)

    # ---------- TransactionAmt: fraud skews to round/larger amounts ----------
    base_amt = rng.lognormal(mean=4.0, sigma=1.1, size=n)
    fraud_bump = rng.lognormal(mean=4.8, sigma=1.3, size=n)
    amt = np.where(fraud_mask, fraud_bump, base_amt).astype(np.float32)
    data["TransactionAmt"] = np.round(amt, 3)

    # ---------- ProductCD: fraud over-represented in 'C' and 'H' ----------
    legit_p = [0.74, 0.06, 0.06, 0.10, 0.04]
    fraud_p = [0.30, 0.40, 0.20, 0.06, 0.04]
    pcd = np.empty(n, dtype=object)
    pcd[~fraud_mask] = rng.choice(PRODUCT_CDS, size=(~fraud_mask).sum(), p=legit_p)
    pcd[fraud_mask] = rng.choice(PRODUCT_CDS, size=fraud_mask.sum(), p=fraud_p)
    data["ProductCD"] = pcd

    # ---------- card1-card6 ----------
    data["card1"] = rng.integers(1000, 18500, size=n, dtype=np.int32)
    data["card2"] = _inject_nans(rng.integers(100, 600, size=n).astype(np.float32),
                                rate=0.015, rng=rng)
    data["card3"] = _inject_nans(rng.choice([150.0, 185.0], size=n,
                                           p=[0.88, 0.12]).astype(np.float32),
                                rate=0.003, rng=rng)
    data["card4"] = _choice_with_nan(CARD4, n, rng, nan_rate=0.003,
                                    p=[0.65, 0.30, 0.03, 0.02])
    data["card5"] = _inject_nans(rng.integers(100, 240, size=n).astype(np.float32),
                                rate=0.007, rng=rng)
    data["card6"] = _choice_with_nan(CARD6, n, rng, nan_rate=0.003,
                                    p=[0.55, 0.44, 0.005, 0.005])

    # ---------- addr ----------
    data["addr1"] = _inject_nans(rng.integers(100, 540, size=n).astype(np.float32),
                                rate=0.11, rng=rng)
    data["addr2"] = _inject_nans(rng.choice([87.0, 60.0, 96.0], size=n,
                                           p=[0.95, 0.03, 0.02]).astype(np.float32),
                                rate=0.11, rng=rng)

    # ---------- email domains: fraud more often uses anonymous/protonmail ----------
    legit_email_p = np.array([0.30, 0.20, 0.15, 0.02, 0.05, 0.08, 0.07, 0.05, 0.03, 0.02, 0.01, 0.02])
    legit_email_p = legit_email_p / legit_email_p.sum()
    fraud_email_p = np.array([0.18, 0.10, 0.08, 0.25, 0.03, 0.04, 0.05, 0.03, 0.02, 0.02, 0.15, 0.05])
    fraud_email_p = fraud_email_p / fraud_email_p.sum()
    pe = np.empty(n, dtype=object)
    pe[~fraud_mask] = rng.choice(EMAIL_DOMAINS, size=(~fraud_mask).sum(), p=legit_email_p)
    pe[fraud_mask] = rng.choice(EMAIL_DOMAINS, size=fraud_mask.sum(), p=fraud_email_p)
    nan_mask = rng.random(n) < 0.16
    pe[nan_mask] = np.nan
    data["P_emaildomain"] = pe

    re_arr = rng.choice(EMAIL_DOMAINS, size=n, p=legit_email_p).astype(object)
    re_arr[rng.random(n) < 0.76] = np.nan  # R_emaildomain is mostly missing
    data["R_emaildomain"] = re_arr

    # ---------- M1-M9 (T/F/NA) ----------
    for i in range(1, 10):
        col = f"M{i}"
        nan_rate = 0.45 if i in (1, 2, 3, 5, 7, 8, 9) else 0.30
        if i == 4:
            vals = rng.choice(["M0", "M1", "M2"], size=n, p=[0.55, 0.25, 0.20])
        else:
            # Fraud rows flip a couple of these toward 'F'
            base_p = [0.85, 0.15]
            fraud_p = [0.45, 0.55] if i in (4, 5, 6) else base_p
            arr = np.empty(n, dtype=object)
            arr[~fraud_mask] = rng.choice(M_VALUES, size=(~fraud_mask).sum(), p=base_p)
            arr[fraud_mask] = rng.choice(M_VALUES, size=fraud_mask.sum(), p=fraud_p)
            vals = arr
        nan_mask = rng.random(n) < nan_rate
        vals = vals.astype(object)
        vals[nan_mask] = np.nan
        data[col] = vals

    # ---------- C1-C14: counts (numeric). Fraud rows have inflated counts on a subset ----------
    for i in range(1, 15):
        base = rng.negative_binomial(2, 0.3, size=n).astype(np.float32)
        if i in (1, 2, 6, 11, 13, 14):
            bump = rng.negative_binomial(6, 0.25, size=n).astype(np.float32)
            base = np.where(fraud_mask, base + bump, base)
        data[f"C{i}"] = base

    # ---------- D1-D15: time deltas with high NaN. Fraud has tighter D1/D2/D15 ----------
    for i in range(1, 16):
        nan_rate = {1: 0.20, 2: 0.48, 3: 0.45, 4: 0.28, 5: 0.52,
                    6: 0.88, 7: 0.93, 8: 0.87, 9: 0.87, 10: 0.13,
                    11: 0.48, 12: 0.89, 13: 0.89, 14: 0.89, 15: 0.16}.get(i, 0.5)
        legit = rng.gamma(shape=2.0, scale=120.0, size=n).astype(np.float32)
        fraud = rng.gamma(shape=1.2, scale=30.0, size=n).astype(np.float32)
        if i in (1, 2, 4, 15):
            arr = np.where(fraud_mask, fraud, legit)
        else:
            arr = legit
        data[f"D{i}"] = _inject_nans(arr, rate=nan_rate, rng=rng)

    # ---------- V1-V100 (anonymized numerics, heavy NaN) ----------
    # Pick a handful of "informative" V columns whose mean shifts for fraud
    informative_v = {12, 13, 14, 15, 20, 30, 38, 45, 67, 87}
    for i in range(1, 101):
        nan_rate = rng.uniform(0.05, 0.55)
        if i in informative_v:
            legit = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            fraud = rng.normal(2.0, 1.2, size=n).astype(np.float32)
            arr = np.where(fraud_mask, fraud, legit)
        else:
            arr = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        data[f"V{i}"] = _inject_nans(arr, rate=nan_rate, rng=rng)

    # ---------- Identity features (sparse — present in ~25% of rows) ----------
    id_present = rng.random(n) < 0.25

    device_type = _choice_with_nan(DEVICE_TYPES, n, rng, nan_rate=0.0,
                                    p=[0.6, 0.4]).astype(object)
    device_type[~id_present] = np.nan
    data["DeviceType"] = device_type
    device_info = _choice_with_nan(DEVICE_INFOS, n, rng, nan_rate=0.0).astype(object)
    device_info[~id_present] = np.nan
    data["DeviceInfo"] = device_info

    for i in range(12, 39):
        col = f"id_{i:02d}"
        if col in ID_STR_COLS:
            if i == 30:
                vals = rng.choice(ID_30_VALUES, size=n)
            elif i == 31:
                vals = rng.choice(ID_31_VALUES, size=n)
            elif i == 33:
                vals = rng.choice(ID_33_VALUES, size=n)
            elif i in (12, 15, 16, 27, 28, 29, 35, 36, 37, 38):
                vals = rng.choice(["Found", "NotFound", "New"],
                                    size=n, p=[0.55, 0.40, 0.05])
            else:
                vals = rng.choice(["T", "F"], size=n, p=[0.5, 0.5])
            vals = vals.astype(object)
            vals[~id_present] = np.nan
            data[col] = vals
        else:
            arr = rng.normal(0, 1, size=n).astype(np.float32)
            arr[~id_present] = np.nan
            data[col] = arr

    # ---------- target last so it stays an int column ----------
    data["isFraud"] = is_fraud

    # Single DataFrame construction from all columns at once avoids the
    # per-column-insert fragmentation that repeated `df[col] = ...` causes.
    df = pd.DataFrame(data)

    # Reorder so isFraud is near the front like the real file
    cols = df.columns.tolist()
    cols.remove("isFraud")
    insert_at = cols.index("TransactionDT")
    cols.insert(insert_at, "isFraud")
    df = df[cols]

    return df


if __name__ == "__main__":
    out = generate_synthetic_ieee(n_rows=20_000)
    print(out.shape, "fraud_rate =", out["isFraud"].mean())
    print(out.dtypes.value_counts())
