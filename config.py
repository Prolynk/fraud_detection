from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MLRUNS_DIR = ROOT / "mlruns"

KAGGLE_COMPETITION = "ieee-fraud-detection"
TARGET_COL = "isFraud"
ID_COL = "TransactionID"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALID_SIZE = 0.1

MLFLOW_EXPERIMENT = "fraud-detection-xgb"
