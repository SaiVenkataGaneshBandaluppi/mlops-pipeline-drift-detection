"""
MIT License — Prediction logic: load model artefacts and run inference.
"""
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from src.train import CATEGORICAL_COLUMNS, ENCODER_PATH, MODEL_PATH, NUMERIC_COLUMNS

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


class ModelNotLoadedError(RuntimeError):
    """Raised when the model or encoders have not been loaded yet."""


class PredictionEngine:
    """Loads model and encoders from disk; serves single and batch predictions."""

    def __init__(self, model_path: Path = MODEL_PATH, encoder_path: Path = ENCODER_PATH) -> None:
        self.model_path = model_path
        self.encoder_path = encoder_path
        self._model = None
        self._encoders: dict = {}

    def load(self) -> None:
        """Load model and encoders from disk. Call once at startup."""
        if not self.model_path.exists():
            raise ModelNotLoadedError(
                f"Model artefact not found at {self.model_path}. Run train.py first."
            )
        if not self.encoder_path.exists():
            raise ModelNotLoadedError(
                f"Encoder artefact not found at {self.encoder_path}. Run train.py first."
            )
        with open(self.model_path, "rb") as fh:
            self._model = pickle.load(fh)  # nosec B301 — internal model artefact, path not user-supplied
        with open(self.encoder_path, "rb") as fh:
            self._encoders = pickle.load(fh)  # nosec B301 — internal encoder artefact, path not user-supplied
        logger.info("Model and encoders loaded from %s", self.model_path)

    def _encode_features(self, raw: dict[str, Any]) -> np.ndarray:
        """Encode a single feature dict into a model-ready numpy array."""
        row: dict[str, Any] = {}

        for col in NUMERIC_COLUMNS:
            val = raw.get(col, 0)
            try:
                row[col] = float(val)
            except (TypeError, ValueError):
                row[col] = 0.0

        for col in CATEGORICAL_COLUMNS:
            val = str(raw.get(col, ""))
            enc = self._encoders.get(col)
            if enc is None:
                row[col] = 0
            else:
                known = set(enc.classes_)
                safe_val = val if val in known else enc.classes_[0]
                row[col] = int(enc.transform([safe_val])[0])

        return np.array([[row[col] for col in FEATURE_COLUMNS]], dtype=float)

    def predict_single(self, features: dict[str, Any]) -> tuple[int, float]:
        """
        Run inference on a single feature dict.

        Returns:
            Tuple of (predicted class 0/1, probability of class 1).
        """
        if self._model is None:
            raise ModelNotLoadedError("Call load() before predicting.")
        x = self._encode_features(features)
        prediction = int(self._model.predict(x)[0])
        probability = float(self._model.predict_proba(x)[0, 1])
        return prediction, probability

    def predict_batch(self, records: list[dict[str, Any]]) -> list[tuple[int, float]]:
        """
        Run inference on a list of feature dicts.

        Returns:
            List of (predicted class, probability) tuples.
        """
        if self._model is None:
            raise ModelNotLoadedError("Call load() before predicting.")
        results = []
        for record in records:
            pred, prob = self.predict_single(record)
            results.append((pred, prob))
        return results


# Module-level singleton; initialised by the API on startup
engine = PredictionEngine()
