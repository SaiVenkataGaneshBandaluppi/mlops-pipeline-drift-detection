"""
MIT License — APScheduler background job: triggers drift checks automatically
every N predictions and on a fixed time interval.
"""
import logging
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.database import count_predictions_since, get_total_predictions
from src.drift_detector import detector

logger = logging.getLogger(__name__)

DRIFT_CHECK_INTERVAL_PREDICTIONS = 100
DRIFT_CHECK_INTERVAL_MINUTES = 30

_last_checked_prediction_id: int = 0
_scheduler: Optional[BackgroundScheduler] = None


def _maybe_run_drift_check(db_path: str = "mlops.db") -> None:
    """
    Run drift check if enough new predictions have accumulated since the last check,
    or if the time-interval trigger fires.
    """
    global _last_checked_prediction_id

    total = get_total_predictions(db_path)
    new_since_last = count_predictions_since(_last_checked_prediction_id, db_path)

    if new_since_last >= DRIFT_CHECK_INTERVAL_PREDICTIONS or total > 0:
        logger.info(
            "Drift check triggered: %d new predictions since last check (total: %d)",
            new_since_last, total,
        )
        try:
            detector.run_drift_check(db_path)
            _last_checked_prediction_id = total
        except Exception as exc:
            logger.error("Drift check failed: %s", exc)
    else:
        logger.debug(
            "Drift check skipped: only %d new predictions since last check",
            new_since_last,
        )


def start_scheduler(db_path: str = "mlops.db") -> BackgroundScheduler:
    """Initialise and start the background scheduler. Returns the scheduler instance."""
    global _scheduler

    if _scheduler is not None and _scheduler.running:
        logger.warning("Scheduler already running — skipping start")
        return _scheduler

    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(
        func=lambda: _maybe_run_drift_check(db_path),
        trigger=IntervalTrigger(minutes=DRIFT_CHECK_INTERVAL_MINUTES),
        id="drift_monitor",
        name="Drift Monitor",
        replace_existing=True,
    )
    _scheduler.start()
    logger.info(
        "Background drift scheduler started (interval: %d min, prediction threshold: %d)",
        DRIFT_CHECK_INTERVAL_MINUTES,
        DRIFT_CHECK_INTERVAL_PREDICTIONS,
    )
    return _scheduler


def stop_scheduler() -> None:
    """Gracefully shut down the background scheduler."""
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("Background scheduler stopped")
