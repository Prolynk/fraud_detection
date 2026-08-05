# E-Commerce Fraud Detection Scoring Engine

Real-time fraud scoring for e-commerce transactions. A trained **XGBoost** classifier
returns a fraud probability for each transaction, **SHAP** explains why a transaction
was flagged, every experiment is tracked with **MLflow**, and the model is served behind
a **FastAPI** endpoint packaged in **Docker**.

Built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
dataset (~590,540 transactions, ~3.5% fraud).

---

## Why this design

| Requirement | Decision |
|---|---|
| Tabular data, strong class imbalance | XGBoost with `scale_pos_weight`; evaluate on PR-AUC, not accuracy |
| Heavy, structured missingness (V/D/identity columns) | Keep NaN — XGBoost splits on missingness natively, no imputation |
| Real-time inference | FastAPI with sync handlers + a pre-loaded in-memory model; latency benchmarked |
| Analyst trust / explainability | SHAP per-prediction contributions returned by the API |
| Reproducibility | MLflow logs params, metrics, and model artifacts for every run |
| Deploy anywhere | Single Docker image, non-root, with a healthcheck |

## Architecture

```
raw transaction ─▶ FeaturePipeline ─▶ XGBoost ─▶ probability
                   (encode + NaN)              └▶ SHAP ─▶ top contributions
                                                          │
                            MLflow  ◀── train.py          ▼
                                              FastAPI /predict /explain
```

```
src/
  data/load_data.py            Kaggle download + transaction/identity merge
  data/synthetic.py            Offline 590K synthetic stand-in (FRAUD_USE_SYNTHETIC=1)
  features/feature_engineering.py  Label-encode categoricals, time features, NaN-preserving
  models/train.py              5 XGBoost configs, MLflow tracking, best-model selection
  explainability/shap_analysis.py  Global SHAP plots + per-prediction explainer
  api/main.py                  FastAPI: /health /predict /explain
scripts/bench_latency.py       p50/p95/p99 latency benchmark
notebooks/01_eda.ipynb         Exploratory data analysis (matplotlib/seaborn)
tests/test_pipeline.py         Feature-pipeline sanity tests
```

## Results

<!-- RESULTS:START -->
Five XGBoost configurations trained on 413K transactions and evaluated on a held-out
118K test split (stratified, ~3.5% fraud). Ranked by validation ROC-AUC:

**Data & evaluation:** these numbers come from the real Kaggle IEEE-CIS
`train_transaction`/`train_identity` data (not the synthetic offline stand-in). The
train/valid/test split is random and stratified on the label, not time-based, even
though the underlying fraud task is temporal (`TransactionDT` is a real clock).
A time-based split — train on earlier transactions, test on later ones — is the more
realistic evaluation and would likely score lower, since it can't rely on future
transactions' derived features to help characterize the past.

| Config | Valid AUC | Test AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|
| **wide-trees** (best) | **0.9629** | **0.9667** | **0.8216** | 0.7783 |
| deeper | 0.9589 | 0.9614 | 0.7772 | 0.7334 |
| regularised | 0.9576 | 0.9602 | 0.7646 | 0.7192 |
| baseline | 0.9533 | 0.9544 | 0.7362 | 0.6915 |
| fast-shallow | 0.9361 | 0.9359 | 0.6506 | 0.6198 |

Best model (`wide-trees`) is serialized to `models/best_model.json`. On the heavily
imbalanced test set it reaches **0.967 ROC-AUC** and **0.822 PR-AUC** (vs. a 0.035
no-skill baseline for PR-AUC). **Operating threshold = 0.71**, chosen by maximizing F1
on the validation fold (not the default 0.5 — `scale_pos_weight` shifts the probability
scale, so a fixed 0.5 cutoff mostly measures miscalibration rather than model quality).

**Top fraud signals** (mean \|SHAP\|, from `reports/shap_summary.png`): `TransactionAmt`,
`C13`, `C1`, `card1`, `card6`, `card2`, `TransactionDT`, `C14` — transaction amount,
card identity, and the velocity/count features dominate.

**Serving latency** (`/predict`, single uvicorn worker, n=1000): p50 **341 ms**,
p95 565 ms, p99 783 ms.
<!-- RESULTS:END -->

Five configurations are trained and compared (`baseline`, `deeper`, `fast-shallow`,
`regularised`, `wide-trees`); the best by validation ROC-AUC is serialized to
`models/best_model.json`.

## Quickstart

```bash
# 1. Environment
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 2. Data — place a valid kaggle.json at %USERPROFILE%\.kaggle\, then:
python -m src.data.load_data
#    (no Kaggle access? run fully offline on synthetic data:)
#    set FRAUD_USE_SYNTHETIC=1   &&   python -m src.models.train

# 3. Train (logs to MLflow) + explain
python -m src.models.train
python -m src.explainability.shap_analysis
mlflow ui --backend-store-uri mlruns      # http://127.0.0.1:5000

# 4. Serve
uvicorn src.api.main:app --reload         # http://127.0.0.1:8000/docs

# 5. Benchmark latency
python scripts/bench_latency.py --n 1000
```

## API

Interactive OpenAPI docs at `/docs` once the server is running.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Readiness probe (reports `model_ready`) |
| POST | `/predict` | Fraud probability + binary decision + latency |
| POST | `/explain` | Same as predict plus top SHAP feature contributions |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "features": {"TransactionAmt": 125.50, "ProductCD": "W", "card4": "visa",
               "P_emaildomain": "gmail.com", "DeviceType": "desktop"},
  "threshold": 0.5
}'
```

Unknown feature keys are ignored and missing keys become NaN, so the endpoint accepts
partial transaction records.

`/predict` and `/explain` are plain sync `def` handlers, not `async def`. FastAPI runs
sync handlers in a threadpool, which is the right choice here: inference is CPU-bound
(XGBoost + SHAP), so there's no I/O to `await` and `async def` would just serialize
requests onto the single event loop thread instead of spreading them across the pool.

## Docker

```bash
# Train first so models/best_model.json exists, then:
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
# health: curl http://localhost:8000/health
```

## Tests

```bash
pytest -q
```

## Tech stack

Python 3.12 · XGBoost · scikit-learn · pandas/NumPy · SHAP · MLflow · FastAPI · Docker

## License

[MIT](LICENSE)
