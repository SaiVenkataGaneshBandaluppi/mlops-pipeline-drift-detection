"""
MIT License — Health check endpoint.
"""
import logging

from fastapi import APIRouter

from api.schemas import HealthResponse
from src.database import get_total_predictions
from src.drift_detector import detector
from src.predict import engine

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return the liveness and readiness status of the API."""
    model_loaded = engine._model is not None
    reference_loaded = detector._reference_df is not None

    try:
        get_total_predictions()
        db_ok = True
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        db_ok = False

    return HealthResponse(
        status="ok" if (model_loaded and db_ok) else "degraded",
        model_loaded=model_loaded,
        reference_data_loaded=reference_loaded,
        database_ok=db_ok,
    )
