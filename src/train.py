"""
MIT License — Training pipeline for the Adult Income XGBoost classifier.

Loads the UCI Adult Income dataset, preprocesses features, trains an XGBoost
model, evaluates it, saves model artefacts, and logs metrics to SQLite.
"""
import io
import logging
import pickle
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.database import initialise_database, insert_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]
CATEGORICAL_COLUMNS = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]
NUMERIC_COLUMNS = [
    "age", "fnlwgt", "education-num", "capital-gain",
    "capital-loss", "hours-per-week",
]
TARGET_COLUMN = "income"
MODEL_PATH = Path("models/model.pkl")
REFERENCE_DATA_PATH = Path("data/reference.csv")
ENCODER_PATH = Path("models/encoders.pkl")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def download_dataset(url: str = DATASET_URL) -> pd.DataFrame:
    """Download the Adult Income dataset and return a cleaned DataFrame."""
    logger.info("Downloading dataset from %s", url)
    with httpx.Client(timeout=30.0) as client:
        response = client.get(url)
        response.raise_for_status()
    df = pd.read_csv(
        io.StringIO(response.text),
        names=COLUMN_NAMES,
        skipinitialspace=True,
        na_values="?",
    )
    logger.info("Downloaded %d rows", len(df))
    return df


def preprocess(df: pd.DataFrame, encoders: Optional[dict] = None) -> tuple[pd.DataFrame, dict]:
    """
    Preprocess the raw dataframe: handle missing values, encode categoricals.

    Args:
        df: Raw input DataFrame.
        encoders: Fitted LabelEncoders from training. Pass None to fit new ones.

    Returns:
        Tuple of (processed DataFrame, encoders dict).
    """
    df = df.copy()

    # Drop rows where target or key features are missing
    df.dropna(subset=[TARGET_COLUMN], inplace=True)

    # Fill missing categoricals with the most frequent value
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Fill missing numerics with median
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Encode target
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.strip().map({"<=50K": 0, ">50K": 1})

    fit_new = encoders is None
    if fit_new:
        encoders = {}

    # Encode categorical columns
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        if fit_new:
            enc = LabelEncoder()
            df[col] = enc.fit_transform(df[col].astype(str))
            encoders[col] = enc
        else:
            enc = encoders[col]
            # Handle unseen labels by mapping to 0
            known = set(enc.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x, k=known: x if x in k else enc.classes_[0]
            )
            df[col] = enc.transform(df[col])

    return df, encoders


def train(db_path: str = "mlops.db") -> None:
    """
    Full training pipeline: download → preprocess → train → evaluate → save.
    """
    initialise_database(db_path)

    df_raw = download_dataset()
    df, encoders = preprocess(df_raw)

    feature_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    x = df[feature_cols].values
    y = df[TARGET_COLUMN].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    logger.info("Training XGBoost on %d samples", len(x_train))
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=False)

    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_prob))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))

    logger.info("Accuracy: %.4f | F1: %.4f | AUC: %.4f | Precision: %.4f | Recall: %.4f",
                acc, f1, auc, prec, rec)

    # Save model
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)
    logger.info("Model saved to %s", MODEL_PATH)

    # Save encoders
    with open(ENCODER_PATH, "wb") as fh:
        pickle.dump(encoders, fh)
    logger.info("Encoders saved to %s", ENCODER_PATH)

    # Save reference dataset (training split only, features + target)
    REFERENCE_DATA_PATH.parent.mkdir(exist_ok=True)
    reference_df = df[feature_cols + [TARGET_COLUMN]].iloc[:len(x_train)].copy()
    reference_df.to_csv(REFERENCE_DATA_PATH, index=False)
    logger.info("Reference dataset saved to %s (%d rows)", REFERENCE_DATA_PATH, len(reference_df))

    # Log metrics to database
    insert_metrics(acc, f1, auc, prec, rec, db_path)
    logger.info("Metrics logged to database")


if __name__ == "__main__":
    train()
