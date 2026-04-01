"""
MIT License — Prediction endpoints: single and batch inference.
"""
import logging

from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.database import insert_prediction
from src.predict import ModelNotLoadedError, engine

logger = logging.getLogger(__name__)
router = APIRouter()
limiter = Limiter(key_func=get_remote_address)

_LABEL_MAP = {0: "<=50K", 1: ">50K"}


def _make_prediction_response(
    features: dict,
    request_obj: PredictionRequest,
) -> PredictionResponse:
    """Run prediction and log to database; return the response object."""
    try:
        prediction, probability = engine.predict_single(features)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail="Model not available") from exc
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    try:
        row_id = insert_prediction(features, prediction, probability)
    except Exception as exc:
        logger.error("Failed to log prediction to database: %s", exc)
        row_id = -1

    return PredictionResponse(
        prediction=prediction,
        probability=round(probability, 4),
        label=_LABEL_MAP[prediction],
        prediction_id=row_id,
    )


@router.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
@limiter.limit("10/minute")
def predict_single(request: Request, body: PredictionRequest) -> PredictionResponse:
    """
    Run inference on a single record.

    Returns the predicted income class (0 = <=50K, 1 = >50K) and the
    probability of the positive class.
    """
    features = body.to_feature_dict()
    return _make_prediction_response(features, body)


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
@limiter.limit("10/minute")
def predict_batch(request: Request, body: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Run inference on a batch of up to 500 records.
    """
    responses = []
    for record in body.records:
        features = record.to_feature_dict()
        responses.append(_make_prediction_response(features, record))

    return BatchPredictionResponse(predictions=responses, count=len(responses))
