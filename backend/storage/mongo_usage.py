"""MongoDB storage thresholds, alerts, and upload policy."""

from pymongo import MongoClient

from ..config import (
    MONGODB_APPLICATION_QUOTA_BYTES,
    MONGODB_MAX_MODEL_FILE_BYTES,
    MONGODB_STORAGE_CRITICAL_BYTES,
    MONGODB_STORAGE_WARNING_BYTES,
)
from . import mongo_storage_stats


def _storage_level(bytes_used: int) -> str:
    if bytes_used >= MONGODB_STORAGE_CRITICAL_BYTES:
        return "critical"
    if bytes_used >= MONGODB_STORAGE_WARNING_BYTES:
        return "warning"
    return "ok"


def _alert(
    *,
    code: str,
    level: str,
    title: str,
    message: str,
    metric: str,
    used: int,
    warning_threshold: int | None,
    critical_threshold: int | None,
    limit: int,
) -> dict:
    return {
        "code": code,
        "level": level,
        "title": title,
        "message": message,
        "metric": metric,
        "used": used,
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "limit": limit,
    }


def build_usage_report(client: MongoClient) -> dict:
    stats = mongo_storage_stats.get_stats(client)
    bytes_used = stats["bytes_used"]

    alerts: list[dict] = []

    storage_level = _storage_level(bytes_used)
    if storage_level == "critical":
        alerts.append(
            _alert(
                code="STORAGE_CRITICAL",
                level="critical",
                title="Storage Critical",
                message=(
                    "MongoDB storage is at or above the critical threshold "
                    f"({MONGODB_STORAGE_CRITICAL_BYTES // (1024 * 1024)} MB). "
                    "New model uploads are disabled until usage is reduced "
                    "(for example, delete unused models)."
                ),
                metric="storage",
                used=bytes_used,
                warning_threshold=MONGODB_STORAGE_WARNING_BYTES,
                critical_threshold=MONGODB_STORAGE_CRITICAL_BYTES,
                limit=MONGODB_APPLICATION_QUOTA_BYTES,
            )
        )
    elif storage_level == "warning":
        alerts.append(
            _alert(
                code="STORAGE_WARNING",
                level="warning",
                title="Storage Warning",
                message=(
                    "MongoDB storage is approaching the Atlas free-tier limit "
                    f"({MONGODB_APPLICATION_QUOTA_BYTES // (1024 * 1024)} MB). "
                    "Uploads will be blocked at the critical threshold."
                ),
                metric="storage",
                used=bytes_used,
                warning_threshold=MONGODB_STORAGE_WARNING_BYTES,
                critical_threshold=MONGODB_STORAGE_CRITICAL_BYTES,
                limit=MONGODB_APPLICATION_QUOTA_BYTES,
            )
        )

    return {
        "usage": {
            "storage_bytes": bytes_used,
            "storage_warning_bytes": MONGODB_STORAGE_WARNING_BYTES,
            "storage_critical_bytes": MONGODB_STORAGE_CRITICAL_BYTES,
            "storage_limit_bytes": MONGODB_APPLICATION_QUOTA_BYTES,
            "max_upload_bytes": MONGODB_MAX_MODEL_FILE_BYTES,
            "uploads_blocked": storage_level == "critical",
        },
        "alerts": alerts,
    }


def uploads_allowed_at_bytes(bytes_used: int, new_bytes: int) -> None:
    """Raise when new model bytes (metadata + file) must be rejected."""
    from .mongo_limits import MongoQuotaExceededError, MongoStorageCriticalError

    projected = bytes_used + new_bytes

    if bytes_used >= MONGODB_STORAGE_CRITICAL_BYTES or projected > MONGODB_STORAGE_CRITICAL_BYTES:
        raise MongoStorageCriticalError(
            bytes_used,
            new_bytes,
            MONGODB_STORAGE_CRITICAL_BYTES,
            MONGODB_APPLICATION_QUOTA_BYTES,
        )

    if projected > MONGODB_APPLICATION_QUOTA_BYTES:
        raise MongoQuotaExceededError(
            bytes_used,
            new_bytes,
            MONGODB_APPLICATION_QUOTA_BYTES,
        )