"""
MIT License — Monitoring endpoints: drift reports, drift history, metrics, dashboard summary.
"""
import logging

from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from api.schemas import (
    DashboardSummary,
    DriftHistoryItem,
    DriftHistoryResponse,
    DriftReportResponse,
    MetricsResponse,
)
from src.database import (
    get_drift_history,
    get_latest_drift_report,
    get_latest_metrics,
    get_recent_predictions,
    get_total_predictions,
)
from src.drift_detector import detector

logger = logging.getLogger(__name__)
router = APIRouter()
limiter = Limiter(key_func=get_remote_address)


@router.get("/monitor/drift", response_model=DriftReportResponse, tags=["Monitoring"])
@limiter.limit("60/minute")
def get_latest_drift(request: Request) -> DriftReportResponse:
    """Return the most recent drift report."""
    report = get_latest_drift_report()
    if report is None:
        return DriftReportResponse(
            overall_drift_score=0.0,
            drift_detected=False,
            drifted_features=[],
            feature_scores={},
            drift_threshold=detector.drift_threshold,
            status="no_data",
            message="No drift reports available yet",
        )
    report_data = report["report_json"]
    return DriftReportResponse(
        id=report["id"],
        timestamp=report["timestamp"],
        overall_drift_score=report_data.get("overall_drift_score", 0.0),
        drift_detected=report["drift_detected"],
        drifted_features=report_data.get("drifted_features", []),
        feature_scores=report_data.get("feature_scores", {}),
        drift_threshold=report_data.get("drift_threshold", detector.drift_threshold),
        status="ok",
    )


@router.get("/monitor/history", response_model=DriftHistoryResponse, tags=["Monitoring"])
@limiter.limit("60/minute")
def get_drift_history_endpoint(request: Request, limit: int = 50) -> DriftHistoryResponse:
    """Return drift history (up to 100 records)."""
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100")
    history = get_drift_history(limit=limit)
    items = [
        DriftHistoryItem(
            id=row["id"],
            timestamp=row["timestamp"],
            drift_score=row["drift_score"],
            drift_detected=row["drift_detected"],
        )
        for row in history
    ]
    return DriftHistoryResponse(history=items, count=len(items))


@router.get("/monitor/metrics", response_model=MetricsResponse, tags=["Monitoring"])
@limiter.limit("60/minute")
def get_metrics(request: Request) -> MetricsResponse:
    """Return the latest training metrics."""
    metrics = get_latest_metrics()
    if metrics is None:
        raise HTTPException(
            status_code=404, detail="No metrics available. Run the training pipeline first."
        )
    return MetricsResponse(**metrics)


@router.get("/monitor/summary", response_model=DashboardSummary, tags=["Monitoring"])
@limiter.limit("60/minute")
def get_dashboard_summary(request: Request) -> DashboardSummary:
    """Return aggregated data for the monitoring dashboard."""
    total = get_total_predictions()
    metrics_row = get_latest_metrics()
    drift_row = get_latest_drift_report()
    recent = get_recent_predictions(limit=20)

    latest_metrics = MetricsResponse(**metrics_row) if metrics_row else None

    latest_drift = None
    if drift_row:
        report_data = drift_row["report_json"]
        latest_drift = DriftReportResponse(
            id=drift_row["id"],
            timestamp=drift_row["timestamp"],
            overall_drift_score=report_data.get("overall_drift_score", 0.0),
            drift_detected=drift_row["drift_detected"],
            drifted_features=report_data.get("drifted_features", []),
            feature_scores=report_data.get("feature_scores", {}),
            drift_threshold=report_data.get("drift_threshold", detector.drift_threshold),
            status="ok",
        )

    return DashboardSummary(
        total_predictions=total,
        latest_metrics=latest_metrics,
        latest_drift=latest_drift,
        recent_predictions=recent,
    )


@router.post("/monitor/drift/run", tags=["Monitoring"])
@limiter.limit("10/minute")
def trigger_drift_check(request: Request) -> dict:
    """Manually trigger a drift check. Returns the drift summary."""
    try:
        result = detector.run_drift_check()
        return {"status": "ok", "result": result}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Manual drift check failed: %s", exc)
        raise HTTPException(status_code=500, detail="Drift check failed") from exc
