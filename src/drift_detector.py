"""
MIT License — Evidently AI drift detection: compares live predictions against
the reference training distribution and generates per-feature drift scores.
"""
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

from src.database import (
    get_prediction_window,
    insert_drift_report,
)
from src.train import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, REFERENCE_DATA_PATH, TARGET_COLUMN

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
DRIFT_THRESHOLD = 0.1
MIN_WINDOW_SIZE = 50


class DriftDetector:
    """Loads the reference dataset and computes drift against recent predictions."""

    def __init__(
        self,
        reference_path: Path = REFERENCE_DATA_PATH,
        drift_threshold: float = DRIFT_THRESHOLD,
    ) -> None:
        self.reference_path = reference_path
        self.drift_threshold = drift_threshold
        self._reference_df: Optional[pd.DataFrame] = None

    def load_reference(self) -> None:
        """Load the reference dataset from disk."""
        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"Reference dataset not found at {self.reference_path}. Run train.py first."
            )
        self._reference_df = pd.read_csv(self.reference_path)
        logger.info("Reference dataset loaded: %d rows", len(self._reference_df))

    def _get_column_mapping(self) -> ColumnMapping:
        """Build Evidently column mapping from feature definitions."""
        return ColumnMapping(
            target=TARGET_COLUMN,
            numerical_features=NUMERIC_COLUMNS,
            categorical_features=CATEGORICAL_COLUMNS,
        )

    def _build_current_df(self, window_records: list[dict[str, Any]]) -> pd.DataFrame:
        """Convert raw prediction window records into a DataFrame for Evidently."""
        df = pd.DataFrame(window_records)
        for col in NUMERIC_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        for col in CATEGORICAL_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype(str)
        # Rename prediction column to match target name
        if "prediction" in df.columns and TARGET_COLUMN not in df.columns:
            df = df.rename(columns={"prediction": TARGET_COLUMN})
        return df

    def run_drift_check(self, db_path: str = "mlops.db") -> dict[str, Any]:
        """
        Fetch recent predictions from the database, run Evidently drift analysis,
        store the report, and return a summary dict.
        """
        if self._reference_df is None:
            self.load_reference()

        window = get_prediction_window(limit=500, db_path=db_path)
        if len(window) < MIN_WINDOW_SIZE:
            logger.info(
                "Skipping drift check: only %d predictions available (minimum %d)",
                len(window), MIN_WINDOW_SIZE,
            )
            return {
                "status": "skipped",
                "reason": f"Need at least {MIN_WINDOW_SIZE} predictions",
                "count": len(window),
            }

        current_df = self._build_current_df(window)

        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(
            reference_data=self._reference_df,
            current_data=current_df,
            column_mapping=self._get_column_mapping(),
        )

        report_dict = report.as_dict()
        summary = self._extract_summary(report_dict)

        insert_drift_report(
            drift_score=summary["overall_drift_score"],
            drift_detected=summary["drift_detected"],
            report_data=summary,
            db_path=db_path,
        )

        logger.info(
            "Drift check complete. Score: %.4f | Detected: %s",
            summary["overall_drift_score"],
            summary["drift_detected"],
        )
        return summary

    def _extract_summary(self, report_dict: dict[str, Any]) -> dict[str, Any]:
        """
        Extract a concise summary from the raw Evidently report dict.
        Returns per-feature drift scores and an aggregate score.
        """
        feature_scores: dict[str, float] = {}
        drifted_features: list[str] = []

        try:
            metrics = report_dict.get("metrics", [])
            for metric_entry in metrics:
                result = metric_entry.get("result", {})

                # DataDriftPreset exposes per-feature drift scores
                drift_by_col = result.get("drift_by_columns", {})
                for col_name, col_data in drift_by_col.items():
                    score = col_data.get("drift_score", 0.0)
                    feature_scores[col_name] = round(float(score), 4)
                    if col_data.get("drift_detected", False):
                        drifted_features.append(col_name)
        except (KeyError, TypeError, AttributeError) as exc:
            logger.warning("Could not fully parse drift report: %s", exc)

        overall_score = (
            float(max(feature_scores.values())) if feature_scores else 0.0
        )
        drift_detected = overall_score > self.drift_threshold or len(drifted_features) > 0

        return {
            "overall_drift_score": round(overall_score, 4),
            "drift_detected": drift_detected,
            "drifted_features": drifted_features,
            "feature_scores": feature_scores,
            "drift_threshold": self.drift_threshold,
            "window_size": None,  # filled by caller if needed
        }


# Module-level singleton
detector = DriftDetector()
