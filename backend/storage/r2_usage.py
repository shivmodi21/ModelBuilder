"""R2 usage thresholds, alerts, and upload policy."""

from pymongo import MongoClient

from ..config import (
    R2_APPLICATION_QUOTA_BYTES,
    R2_CLASS_A_MONTHLY_LIMIT,
    R2_CLASS_A_WARNING_OPS,
    R2_CLASS_B_MONTHLY_LIMIT,
    R2_CLASS_B_WARNING_OPS,
    R2_MAX_MODEL_FILE_BYTES,
    R2_STORAGE_CRITICAL_BYTES,
    R2_STORAGE_WARNING_BYTES,
)
from . import r2_storage_stats


def _storage_level(bytes_used: int) -> str:
    if bytes_used >= R2_STORAGE_CRITICAL_BYTES:
        return "critical"
    if bytes_used >= R2_STORAGE_WARNING_BYTES:
        return "warning"
    return "ok"


def _ops_level(used: int, warning: int, limit: int) -> str:
    if used >= limit:
        return "exhausted"
    if used >= warning:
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
    stats = r2_storage_stats.get_stats(client)
    bytes_used = stats["bytes_used"]
    class_a = stats["class_a_month"]
    class_b = stats["class_b_month"]
    billing_month = stats.get("billing_month")

    alerts: list[dict] = []

    storage_level = _storage_level(bytes_used)
    if storage_level == "critical":
        alerts.append(
            _alert(
                code="STORAGE_CRITICAL",
                level="critical",
                title="Storage Critical",
                message=(
                    "R2 storage is at or above 7.5 GB. New model uploads are "
                    "disabled until usage is reduced (for example, delete unused models)."
                ),
                metric="storage",
                used=bytes_used,
                warning_threshold=R2_STORAGE_WARNING_BYTES,
                critical_threshold=R2_STORAGE_CRITICAL_BYTES,
                limit=R2_APPLICATION_QUOTA_BYTES,
            )
        )
    elif storage_level == "warning":
        alerts.append(
            _alert(
                code="STORAGE_WARNING",
                level="warning",
                title="Storage Warning",
                message=(
                    "R2 storage has reached 7 GB. Uploads will be blocked at "
                    "7.5 GB and the hard cap is 8 GB."
                ),
                metric="storage",
                used=bytes_used,
                warning_threshold=R2_STORAGE_WARNING_BYTES,
                critical_threshold=R2_STORAGE_CRITICAL_BYTES,
                limit=R2_APPLICATION_QUOTA_BYTES,
            )
        )

    class_a_level = _ops_level(
        class_a,
        R2_CLASS_A_WARNING_OPS,
        R2_CLASS_A_MONTHLY_LIMIT,
    )
    if class_a_level == "exhausted":
        alerts.append(
            _alert(
                code="R2_CLASS_A_EXHAUSTED",
                level="critical",
                title="Class A Limit Reached",
                message=(
                    f"Monthly Class A R2 requests for {billing_month} have reached "
                    "the 800,000 limit. New uploads and storage listings are blocked "
                    "(DeleteObject remains free on R2)."
                ),
                metric="class_a",
                used=class_a,
                warning_threshold=R2_CLASS_A_WARNING_OPS,
                critical_threshold=R2_CLASS_A_MONTHLY_LIMIT,
                limit=R2_CLASS_A_MONTHLY_LIMIT,
            )
        )
    elif class_a_level == "warning":
        alerts.append(
            _alert(
                code="R2_CLASS_A_WARNING",
                level="warning",
                title="Class A Usage High",
                message=(
                    f"Monthly Class A R2 requests for {billing_month} have passed "
                    "700,000. The monthly limit is 800,000."
                ),
                metric="class_a",
                used=class_a,
                warning_threshold=R2_CLASS_A_WARNING_OPS,
                critical_threshold=R2_CLASS_A_MONTHLY_LIMIT,
                limit=R2_CLASS_A_MONTHLY_LIMIT,
            )
        )

    class_b_level = _ops_level(
        class_b,
        R2_CLASS_B_WARNING_OPS,
        R2_CLASS_B_MONTHLY_LIMIT,
    )
    if class_b_level == "exhausted":
        alerts.append(
            _alert(
                code="R2_CLASS_B_EXHAUSTED",
                level="critical",
                title="Class B Limit Reached",
                message=(
                    f"Monthly Class B R2 requests for {billing_month} have reached "
                    "8,000,000. Downloads and model loads are blocked."
                ),
                metric="class_b",
                used=class_b,
                warning_threshold=R2_CLASS_B_WARNING_OPS,
                critical_threshold=R2_CLASS_B_MONTHLY_LIMIT,
                limit=R2_CLASS_B_MONTHLY_LIMIT,
            )
        )
    elif class_b_level == "warning":
        alerts.append(
            _alert(
                code="R2_CLASS_B_WARNING",
                level="warning",
                title="Class B Usage High",
                message=(
                    f"Monthly Class B R2 requests for {billing_month} have passed "
                    "7,000,000. The monthly limit is 8,000,000."
                ),
                metric="class_b",
                used=class_b,
                warning_threshold=R2_CLASS_B_WARNING_OPS,
                critical_threshold=R2_CLASS_B_MONTHLY_LIMIT,
                limit=R2_CLASS_B_MONTHLY_LIMIT,
            )
        )

    return {
        "billing_month": billing_month,
        "usage": {
            "storage_bytes": bytes_used,
            "storage_warning_bytes": R2_STORAGE_WARNING_BYTES,
            "storage_critical_bytes": R2_STORAGE_CRITICAL_BYTES,
            "storage_limit_bytes": R2_APPLICATION_QUOTA_BYTES,
            "max_upload_bytes": R2_MAX_MODEL_FILE_BYTES,
            "class_a_month": class_a,
            "class_a_warning": R2_CLASS_A_WARNING_OPS,
            "class_a_limit": R2_CLASS_A_MONTHLY_LIMIT,
            "class_b_month": class_b,
            "class_b_warning": R2_CLASS_B_WARNING_OPS,
            "class_b_limit": R2_CLASS_B_MONTHLY_LIMIT,
            "uploads_blocked": storage_level == "critical"
            or class_a_level == "exhausted",
        },
        "alerts": alerts,
    }


def uploads_allowed_at_bytes(bytes_used: int, new_bytes: int) -> None:
    """Raise when non-essential uploads (new model files) must be rejected."""
    from .r2_limits import R2QuotaExceededError, R2StorageCriticalError

    projected = bytes_used + new_bytes

    if bytes_used >= R2_STORAGE_CRITICAL_BYTES or projected > R2_STORAGE_CRITICAL_BYTES:
        raise R2StorageCriticalError(
            bytes_used,
            new_bytes,
            R2_STORAGE_CRITICAL_BYTES,
            R2_APPLICATION_QUOTA_BYTES,
        )

    if projected > R2_APPLICATION_QUOTA_BYTES:
        raise R2QuotaExceededError(
            bytes_used,
            new_bytes,
            R2_APPLICATION_QUOTA_BYTES,
        )