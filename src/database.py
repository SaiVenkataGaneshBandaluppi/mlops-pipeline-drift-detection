"""
MIT License — SQLite database layer for predictions, drift reports, and metrics.
"""
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)

DATABASE_PATH = "mlops.db"


def _resolve(db_path: Optional[str]) -> str:
    """Return db_path if given, otherwise the module-level DATABASE_PATH.

    Using a helper rather than a mutable default argument means that patching
    DATABASE_PATH in tests takes effect at call time, not at import time.
    """
    return db_path if db_path is not None else DATABASE_PATH


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Create a database connection with row factory enabled."""
    conn = sqlite3.connect(_resolve(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def get_db(db_path: Optional[str] = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager for database connections with automatic commit/rollback."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialise_database(db_path: Optional[str] = None) -> None:
    """Create all tables if they do not already exist."""
    resolved = _resolve(db_path)
    with get_db(resolved) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                input_features TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS drift_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                drift_score REAL NOT NULL,
                drift_detected INTEGER NOT NULL,
                report_json TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                accuracy REAL NOT NULL,
                f1 REAL NOT NULL,
                auc REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(timestamp)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_drift_reports_timestamp ON drift_reports(timestamp)"
        )
    logger.info("Database initialised at %s", resolved)


def insert_prediction(
    input_features: dict[str, Any],
    prediction: int,
    probability: float,
    db_path: Optional[str] = None,
) -> int:
    """Insert a single prediction record and return its row id."""
    timestamp = datetime.utcnow().isoformat()
    with get_db(_resolve(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (timestamp, input_features, prediction, probability)
            VALUES (?, ?, ?, ?)
            """,
            (timestamp, json.dumps(input_features), prediction, probability),
        )
        return cursor.lastrowid


def insert_drift_report(
    drift_score: float,
    drift_detected: bool,
    report_data: dict[str, Any],
    db_path: Optional[str] = None,
) -> int:
    """Insert a drift report record and return its row id."""
    timestamp = datetime.utcnow().isoformat()
    with get_db(_resolve(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO drift_reports (timestamp, drift_score, drift_detected, report_json)
            VALUES (?, ?, ?, ?)
            """,
            (timestamp, drift_score, int(drift_detected), json.dumps(report_data)),
        )
        return cursor.lastrowid


def insert_metrics(
    accuracy: float,
    f1: float,
    auc: float,
    precision_score: float,
    recall_score: float,
    db_path: Optional[str] = None,
) -> int:
    """Insert training metrics and return the row id."""
    timestamp = datetime.utcnow().isoformat()
    with get_db(_resolve(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO metrics (timestamp, accuracy, f1, auc, precision_score, recall_score)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (timestamp, accuracy, f1, auc, precision_score, recall_score),
        )
        return cursor.lastrowid


def get_latest_drift_report(db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Return the most recent drift report or None if no reports exist."""
    with get_db(_resolve(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM drift_reports ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["report_json"] = json.loads(result["report_json"])
    result["drift_detected"] = bool(result["drift_detected"])
    return result


def get_drift_history(limit: int = 50, db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Return the most recent drift reports ordered newest-first."""
    with get_db(_resolve(db_path)) as conn:
        rows = conn.execute(
            "SELECT id, timestamp, drift_score, drift_detected "
            "FROM drift_reports ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {**dict(row), "drift_detected": bool(row["drift_detected"])}
        for row in rows
    ]


def get_latest_metrics(db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Return the most recent training metrics or None."""
    with get_db(_resolve(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM metrics ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def get_recent_predictions(
    limit: int = 100, db_path: Optional[str] = None
) -> list[dict[str, Any]]:
    """Return the most recent predictions ordered newest-first."""
    with get_db(_resolve(db_path)) as conn:
        rows = conn.execute(
            "SELECT id, timestamp, prediction, probability "
            "FROM predictions ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def count_predictions_since(since_id: int, db_path: Optional[str] = None) -> int:
    """Count how many predictions have been made since a given row id."""
    with get_db(_resolve(db_path)) as conn:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM predictions WHERE id > ?",
            (since_id,),
        ).fetchone()
    return row["cnt"] if row else 0


def get_prediction_window(
    limit: int = 500, db_path: Optional[str] = None
) -> list[dict[str, Any]]:
    """Return the most recent N predictions with full feature data for drift analysis."""
    with get_db(_resolve(db_path)) as conn:
        rows = conn.execute(
            "SELECT input_features, prediction FROM predictions ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {**json.loads(row["input_features"]), "prediction": row["prediction"]}
        for row in rows
    ]


def get_total_predictions(db_path: Optional[str] = None) -> int:
    """Return the total number of predictions stored."""
    with get_db(_resolve(db_path)) as conn:
        row = conn.execute("SELECT COUNT(*) as cnt FROM predictions").fetchone()
    return row["cnt"] if row else 0
