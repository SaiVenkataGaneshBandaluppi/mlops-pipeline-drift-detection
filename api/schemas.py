"""
MIT License — Pydantic request/response schemas for the MLOps API.
"""
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Prediction schemas
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    """Single prediction request — all features of the Adult Income dataset."""

    age: int = Field(..., ge=17, le=100, description="Age in years")
    workclass: str = Field(..., min_length=1, max_length=64)
    fnlwgt: int = Field(..., ge=0, le=1_500_000)
    education: str = Field(..., min_length=1, max_length=64)
    education_num: int = Field(..., ge=1, le=16, alias="education-num")
    marital_status: str = Field(..., min_length=1, max_length=64, alias="marital-status")
    occupation: str = Field(..., min_length=1, max_length=64)
    relationship: str = Field(..., min_length=1, max_length=64)
    race: str = Field(..., min_length=1, max_length=64)
    sex: str = Field(..., min_length=1, max_length=16)
    capital_gain: int = Field(..., ge=0, le=99_999, alias="capital-gain")
    capital_loss: int = Field(..., ge=0, le=99_999, alias="capital-loss")
    hours_per_week: int = Field(..., ge=1, le=99, alias="hours-per-week")
    native_country: str = Field(..., min_length=1, max_length=64, alias="native-country")

    model_config = {"populate_by_name": True}

    @field_validator("sex")
    @classmethod
    def validate_sex(cls, value: str) -> str:
        allowed = {"Male", "Female"}
        if value not in allowed:
            raise ValueError(f"sex must be one of {allowed}")
        return value

    def to_feature_dict(self) -> dict[str, Any]:
        """Return a flat dict using the original hyphenated column names."""
        return {
            "age": self.age,
            "workclass": self.workclass,
            "fnlwgt": self.fnlwgt,
            "education": self.education,
            "education-num": self.education_num,
            "marital-status": self.marital_status,
            "occupation": self.occupation,
            "relationship": self.relationship,
            "race": self.race,
            "sex": self.sex,
            "capital-gain": self.capital_gain,
            "capital-loss": self.capital_loss,
            "hours-per-week": self.hours_per_week,
            "native-country": self.native_country,
        }


class PredictionResponse(BaseModel):
    """Single prediction response."""

    prediction: int = Field(..., description="Predicted class: 0 (<=50K) or 1 (>50K)")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probability of income >50K")
    label: str = Field(..., description="Human-readable label")
    prediction_id: int = Field(..., description="Database row id for this prediction")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request — list of feature records."""

    records: list[PredictionRequest] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    predictions: list[PredictionResponse]
    count: int


# ---------------------------------------------------------------------------
# Monitor schemas
# ---------------------------------------------------------------------------

class DriftReportResponse(BaseModel):
    """Drift report response."""

    id: Optional[int] = None
    timestamp: Optional[str] = None
    overall_drift_score: float
    drift_detected: bool
    drifted_features: list[str]
    feature_scores: dict[str, float]
    drift_threshold: float
    status: Optional[str] = None
    message: Optional[str] = None


class DriftHistoryItem(BaseModel):
    """Single item from drift history."""

    id: int
    timestamp: str
    drift_score: float
    drift_detected: bool


class DriftHistoryResponse(BaseModel):
    """Drift history list response."""

    history: list[DriftHistoryItem]
    count: int


class MetricsResponse(BaseModel):
    """Training metrics response."""

    id: int
    timestamp: str
    accuracy: float
    f1: float
    auc: float
    precision_score: float
    recall_score: float


class DashboardSummary(BaseModel):
    """Aggregated data for the dashboard."""

    total_predictions: int
    latest_metrics: Optional[MetricsResponse]
    latest_drift: Optional[DriftReportResponse]
    recent_predictions: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Health schema
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """API health check response."""

    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    reference_data_loaded: bool
    database_ok: bool
    version: str = "1.0.0"
