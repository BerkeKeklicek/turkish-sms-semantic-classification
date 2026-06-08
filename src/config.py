from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DATA_PATH = DATA_DIR / "spam.csv"
SPAM_MODEL_PATH = MODELS_DIR / "spam_label_model.joblib"
CATEGORY_MODEL_PATH = MODELS_DIR / "category_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"

TARGET_CATEGORIES = ["bahis", "kişisel", "banka", "eticaret", "kamu", "otp"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
