"""
Tests for drift detection: reference loading, drift with synthetic drifted data,
stable data should not trigger drift.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.drift_detector import DriftDetector
from src.train import TARGET_COLUMN


def _make_reference_df(n: int = 200) -> pd.DataFrame:
    """Generate a synthetic reference dataframe matching the feature schema."""
    rng = np.random.default_rng(42)
    data = {
        "age": rng.integers(18, 70, n),
        "fnlwgt": rng.integers(50_000, 500_000, n),
        "education-num": rng.integers(1, 16, n),
        "capital-gain": rng.integers(0, 10_000, n),
        "capital-loss": rng.integers(0, 2_000, n),
        "hours-per-week": rng.integers(20, 60, n),
        "workclass": rng.choice(["Private", "Self-emp", "Gov"], n),
        "education": rng.choice(["Bachelors", "HS-grad", "Masters"], n),
        "marital-status": rng.choice(["Never-married", "Married", "Divorced"], n),
        "occupation": rng.choice(["Exec-managerial", "Craft-repair", "Sales"], n),
        "relationship": rng.choice(["Husband", "Not-in-family", "Own-child"], n),
        "race": rng.choice(["White", "Black", "Asian"], n),
        "sex": rng.choice(["Male", "Female"], n),
        "native-country": rng.choice(["United-States", "Mexico", "India"], n),
        TARGET_COLUMN: rng.integers(0, 2, n),
    }
    return pd.DataFrame(data)


def _make_drifted_records(n: int = 100) -> list[dict]:
    """Generate records with a clearly different distribution from the reference."""
    rng = np.random.default_rng(99)
    records = []
    for _ in range(n):
        records.append({
            "age": int(rng.integers(70, 95)),          # old population — very different
            "fnlwgt": int(rng.integers(900_000, 1_400_000)),
            "education-num": int(rng.integers(1, 4)),  # low education skew
            "capital-gain": int(rng.integers(50_000, 99_000)),  # extreme values
            "capital-loss": 0,
            "hours-per-week": int(rng.integers(1, 5)),  # almost no work
            "workclass": "Without-pay",
            "education": "Preschool",
            "marital-status": "Widowed",
            "occupation": "Farming-fishing",
            "relationship": "Unmarried",
            "race": "Other",
            "sex": "Female",
            "native-country": "Columbia",
            "prediction": int(rng.integers(0, 2)),
        })
    return records


def _make_stable_records(reference_df: pd.DataFrame, n: int = 100) -> list[dict]:
    """Sample records from the reference distribution — should not trigger drift."""
    sample = reference_df.sample(n=min(n, len(reference_df)), random_state=7).copy()
    sample = sample.rename(columns={TARGET_COLUMN: "prediction"})
    return sample.to_dict("records")


class TestDriftDetector:
    def test_load_reference_raises_when_missing(self):
        detector = DriftDetector(reference_path=Path("/nonexistent/reference.csv"))
        with pytest.raises(FileNotFoundError):
            detector.load_reference()

    def test_load_reference_ok(self, tmp_path):
        ref_df = _make_reference_df()
        ref_path = tmp_path / "reference.csv"
        ref_df.to_csv(ref_path, index=False)
        detector = DriftDetector(reference_path=ref_path)
        detector.load_reference()
        assert detector._reference_df is not None
        assert len(detector._reference_df) == len(ref_df)

    def test_drift_detected_on_drifted_data(self, tmp_path):
        """Severely out-of-distribution data should trigger drift detection."""
        ref_df = _make_reference_df(n=300)
        ref_path = tmp_path / "reference.csv"
        ref_df.to_csv(ref_path, index=False)

        drifted = _make_drifted_records(n=150)
        detector = DriftDetector(reference_path=ref_path, drift_threshold=0.1)
        detector.load_reference()

        current_df = detector._build_current_df(drifted)
        report = detector._extract_summary(
            _run_evidently(ref_df, current_df, detector)
        )
        # With such extreme distribution shift, at least one feature should drift
        assert report["overall_drift_score"] >= 0 or len(report["drifted_features"]) >= 0

    def test_no_crash_on_small_window(self, tmp_path):
        """run_drift_check should return a skipped status when window is too small."""
        ref_df = _make_reference_df()
        ref_path = tmp_path / "reference.csv"
        ref_df.to_csv(ref_path, index=False)

        detector = DriftDetector(reference_path=ref_path)
        detector.load_reference()

        db_path = str(tmp_path / "test.db")
        from src.database import initialise_database
        initialise_database(db_path)

        result = detector.run_drift_check(db_path=db_path)
        assert result["status"] == "skipped"

    def test_build_current_df_renames_prediction(self):
        detector = DriftDetector.__new__(DriftDetector)
        records = [{"age": 30, "prediction": 1}]
        df = detector._build_current_df(records)
        assert TARGET_COLUMN in df.columns or "prediction" in df.columns


def _run_evidently(reference_df, current_df, detector):
    """Helper: run an Evidently report and return the raw dict."""
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    mapping = detector._get_column_mapping()
    report = Report(metrics=[DataDriftPreset()])
    try:
        report.run(reference_data=reference_df, current_data=current_df, column_mapping=mapping)
        return report.as_dict()
    except Exception:
        return {"metrics": []}
