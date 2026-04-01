"""
Tests for prediction logic: valid input, invalid input, batch predictions.
"""
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.predict import PredictionEngine, ModelNotLoadedError

VALID_FEATURES = {
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def _make_mock_engine() -> PredictionEngine:
    """Create a PredictionEngine with a mocked model and dummy encoders."""
    from sklearn.preprocessing import LabelEncoder
    from src.train import CATEGORICAL_COLUMNS

    engine = PredictionEngine.__new__(PredictionEngine)
    engine.model_path = Path("models/model.pkl")
    engine.encoder_path = Path("models/encoders.pkl")

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0])
    mock_model.predict_proba.return_value = np.array([[0.72, 0.28]])
    engine._model = mock_model

    # Build minimal LabelEncoders for each categorical column
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        enc = LabelEncoder()
        enc.fit([str(VALID_FEATURES.get(col, "Unknown")), "Unknown"])
        encoders[col] = enc
    engine._encoders = encoders

    return engine


class TestPredictionEngine:
    def test_predict_single_returns_tuple(self):
        engine = _make_mock_engine()
        prediction, probability = engine.predict_single(VALID_FEATURES)
        assert isinstance(prediction, int)
        assert isinstance(probability, float)
        assert prediction in (0, 1)
        assert 0.0 <= probability <= 1.0

    def test_predict_single_calls_model(self):
        engine = _make_mock_engine()
        engine.predict_single(VALID_FEATURES)
        assert engine._model.predict.called
        assert engine._model.predict_proba.called

    def test_predict_without_loading_raises(self):
        engine = PredictionEngine()
        with pytest.raises(ModelNotLoadedError):
            engine.predict_single(VALID_FEATURES)

    def test_predict_batch_returns_list(self):
        engine = _make_mock_engine()
        records = [VALID_FEATURES, VALID_FEATURES]
        results = engine.predict_batch(records)
        assert len(results) == 2
        for pred, prob in results:
            assert isinstance(pred, int)
            assert isinstance(prob, float)

    def test_predict_handles_missing_features(self):
        engine = _make_mock_engine()
        # Pass an empty dict — should not crash, just use defaults
        engine._model.predict.return_value = np.array([0])
        engine._model.predict_proba.return_value = np.array([[0.8, 0.2]])
        pred, prob = engine.predict_single({})
        assert isinstance(pred, int)

    def test_predict_handles_unknown_categorical(self):
        engine = _make_mock_engine()
        features = dict(VALID_FEATURES)
        features["workclass"] = "UnknownValue9999"
        engine._model.predict.return_value = np.array([1])
        engine._model.predict_proba.return_value = np.array([[0.3, 0.7]])
        pred, prob = engine.predict_single(features)
        assert pred == 1
        assert prob == pytest.approx(0.7)

    def test_load_raises_when_model_missing(self):
        engine = PredictionEngine(
            model_path=Path("/nonexistent/model.pkl"),
            encoder_path=Path("/nonexistent/encoders.pkl"),
        )
        with pytest.raises(ModelNotLoadedError):
            engine.load()
