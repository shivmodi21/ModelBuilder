import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"

METADATA_DIR = MODELS_DIR / "metadata"


# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)

METADATA_DIR.mkdir(exist_ok=True)


# =========================================================
# CLOUD STORAGE (MongoDB + Cloudflare R2)
# =========================================================

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "model_builder").strip() or "model_builder"
_mongodb_metadata_collection = (
    os.getenv("MONGODB_METADATA_COLLECTION", "").strip()
    or os.getenv("MONGODB_MODELS_COLLECTION", "").strip()
)
MONGODB_METADATA_COLLECTION = _mongodb_metadata_collection or "metadata"
# Backwards-compatible alias (used in docs / older .env files).
MONGODB_MODELS_COLLECTION = MONGODB_METADATA_COLLECTION

R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID", "").strip()
R2_ACCESS_KEY_ID = os.getenv("R2_ACCESS_KEY_ID", "").strip()
R2_SECRET_ACCESS_KEY = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME", "").strip()

_default_r2_endpoint = (
    f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
    if R2_ACCOUNT_ID
    else ""
)
R2_ENDPOINT_URL = (os.getenv("R2_ENDPOINT_URL", _default_r2_endpoint).strip() or _default_r2_endpoint)


def use_cloud_storage() -> bool:
    """Use MongoDB + R2 when all required cloud settings are present."""
    return bool(
        MONGODB_URI
        and R2_ACCESS_KEY_ID
        and R2_SECRET_ACCESS_KEY
        and R2_BUCKET_NAME
    )


R2_MODELS_KEY_PREFIX = "models/"

# Cloudflare R2 free-tier application caps
R2_APPLICATION_QUOTA_BYTES = 8 * 1024 * 1024 * 1024  # 8 GB — maximum total storage
R2_MAX_MODEL_FILE_BYTES = 100 * 1024 * 1024  # 100 MB — maximum individual upload

R2_STORAGE_WARNING_BYTES = 7 * 1024 * 1024 * 1024  # 7 GB — warn before limit
R2_STORAGE_CRITICAL_BYTES = int(7.5 * 1024 * 1024 * 1024)  # 7.5 GB — block new uploads

R2_CLASS_A_MONTHLY_LIMIT = 800_000
R2_CLASS_A_WARNING_OPS = 700_000

R2_CLASS_B_MONTHLY_LIMIT = 8_000_000
R2_CLASS_B_WARNING_OPS = 7_000_000


def model_storage_key(model_id: str) -> str:
    """R2 object key for a saved model pipeline."""
    return f"{R2_MODELS_KEY_PREFIX}{model_id}.pkl"


# =========================================================
# APPLICATION SETTINGS
# =========================================================

API_TITLE = "ML Model Builder API"

API_DESCRIPTION = (
    "Backend API for training, saving, "
    "and using custom binary classification models."
)

API_VERSION = "1.0.0"


# =========================================================
# IN``````````PUT SETTINGS
# =========================================================

TASK_TYPE = "binary_classification"

SUPPORTED_MODELS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "knn",
    "svm",
    "xgboost"
]

SUPPORTED_IMBALANCE_METHODS = [
    "none",
    "random_over_sampling",
    "random_under_sampling",
    "adasyn",
    "smote",
    "smoten",
    "smotenc",
]

SUPPORTED_SAMPLING_LEVELS = [
    0.25,
    0.50,
    0.75,
    1.00,
]

MIN_SAMPLER_NEIGHBORS = 2
MAX_SAMPLER_NEIGHBORS = 10

IMBALANCE_WARNING_THRESHOLD = 0.80

SUPPORTED_FIELD_TYPES = [
    "Numerical",
    "Categorical",
]

SUPPORTED_NUMERICAL_MISSING_STRATEGIES = {
    "mean",
    "median",
    "skip",
}

SUPPORTED_CATEGORICAL_MISSING_STRATEGIES = {
    "mode",
    "skip",
}

SUPPORTED_FEATURE_ENGINEERING = {
    "none",
    "log",
    "log1p",
    "sqrt",
    "square",
}

SUPPORTED_SCALING = {
    "none",
    "standardization",
    "min_max",
    "robust",
    "max_abs",
}

SUPPORTED_ENCODING = {
    "label_encoding",
    "one_hot_encoding",
}

SAFE_UNIQUE_PERCENTAGE = 10
SAFE_COLUMN_INCREASE_PERCENTAGE = 100

NUMERICAL_UNIQUE_PERCENTAGE = 2
MAX_NUMERICAL_UNIQUE_VALUES = 10

# =========================================================
# MODEL CONFIGURATION
# =========================================================
MODEL_CONFIGURATION = {
    "logistic_regression": {
        "parameters": {
            "C": {
                "type": "number",
                "min": 0.0001,
            },
            "penalty": {
                "type": "select",
                "options": ["l2", "l1", "elasticnet"],
            },
            "solver": {
                "type": "select",
                "options": ["lbfgs", "liblinear", "saga"],
            },
            "max_iter": {
                "type": "number",
                "min": 1,
            },
            "class_weight": {
                "type": "select",
                "options": ["balanced"],
            },
        },
    },

    "decision_tree": {
        "parameters": {
            "criterion": {
                "type": "select",
                "options": ["gini", "entropy", "log_loss"],
            },
            "max_depth": {
                "type": "number",
                "min": 1,
            },
            "min_samples_split": {
                "type": "number",
                "min": 2,
            },
            "min_samples_leaf": {
                "type": "number",
                "min": 1,
            },
            "max_features": {
                "type": "select_or_null",
                "options": ["sqrt", "log2", None],
            },
            "class_weight": {
                "type": "select",
                "options": ["balanced", "balanced_subsample"],
            },
        },
    },

    "random_forest": {
        "parameters": {
            "n_estimators": {
                "type": "number",
                "min": 1,
            },
            "criterion": {
                "type": "select",
                "options": ["gini", "entropy", "log_loss"],
            },
            "max_depth": {
                "type": "number",
                "min": 1,
            },
            "min_samples_split": {
                "type": "number",
                "min": 2,
            },
            "min_samples_leaf": {
                "type": "number",
                "min": 1,
            },
            "max_features": {
                "type": "select_or_null",
                "options": ["sqrt", "log2", None],
            },
            "bootstrap": {
                "type": "boolean",
            },
            "class_weight": {
                "type": "select",
                "options": ["balanced", "balanced_subsample"],
            },
        },
    },

    "gradient_boosting": {
        "parameters": {
            "n_estimators": {
                "type": "number",
                "min": 1,
            },
            "learning_rate": {
                "type": "number",
                "min": 0.0001,
            },
            "max_depth": {
                "type": "number",
                "min": 1,
            },
            "min_samples_split": {
                "type": "number",
                "min": 2,
            },
            "min_samples_leaf": {
                "type": "number",
                "min": 1,
            },
            "subsample": {
                "type": "number",
                "min": 0.01,
                "max": 1,
            },
            "criterion": {
                "type": "select",
                "options": ["friedman_mse", "squared_error"],
            },
        },
    },

    "knn": {
        "parameters": {
            "n_neighbors": {
                "type": "number",
                "min": 1,
            },
            "weights": {
                "type": "select",
                "options": ["uniform", "distance"],
            },
            "algorithm": {
                "type": "select",
                "options": ["auto", "ball_tree", "kd_tree", "brute"],
            },
            "leaf_size": {
                "type": "number",
                "min": 1,
            },
            "p": {
                "type": "number",
                "min": 1,
            },
        },
    },

    "svm": {
        "parameters": {
            "C": {
                "type": "number",
                "min": 0.0001,
            },
            "kernel": {
                "type": "select",
                "options": ["linear", "poly", "rbf", "sigmoid"],
            },
            "gamma": {
                "type": "select",
                "options": ["scale", "auto"],
            },
            "degree": {
                "type": "number",
                "min": 1,
            },
            "coef0": {
                "type": "number",
            },
            "class_weight": {
                "type": "select",
                "options": ["balanced"],
            },
        },
    },

    "xgboost": {
        "parameters": {
            "n_estimators": {
                "type": "number",
                "min": 1,
            },
            "learning_rate": {
                "type": "number",
                "min": 0.0001,
            },
            "max_depth": {
                "type": "number",
                "min": 1,
            },
            "min_child_weight": {
                "type": "number",
                "min": 0,
            },
            "subsample": {
                "type": "number",
                "min": 0.01,
                "max": 1,
            },
            "colsample_bytree": {
                "type": "number",
                "min": 0.01,
                "max": 1,
            },
            "gamma": {
                "type": "number",
                "min": 0,
            },
            "reg_alpha": {
                "type": "number",
                "min": 0,
            },
            "reg_lambda": {
                "type": "number",
                "min": 0,
            },
            "scale_pos_weight": {
                "type": "select",
                "options": ["auto"],
            },
        },
    },
}