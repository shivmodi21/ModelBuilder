"""Map R2 limit exceptions to HTTP API errors."""

from ..error_handler import api_error, storage_api_error
from .r2_limits import (
    R2ClassAQuotaExceededError,
    R2ClassBQuotaExceededError,
    R2FileTooLargeError,
    R2QuotaExceededError,
    R2StorageCriticalError,
)

R2_LIMIT_ERRORS = (
    R2FileTooLargeError,
    R2StorageCriticalError,
    R2QuotaExceededError,
    R2ClassAQuotaExceededError,
    R2ClassBQuotaExceededError,
)


def handle_storage_exception(error: Exception, *, code: str, title: str) -> None:
    """Raise structured API errors for R2 limits or generic storage failures."""
    if isinstance(error, R2_LIMIT_ERRORS):
        raise_r2_limit_api_error(error)
    storage_api_error(code=code, title=title, error=error)


def raise_r2_limit_api_error(error: Exception) -> None:
    if isinstance(error, R2FileTooLargeError):
        api_error(
            status_code=413,
            code="STORAGE_FILE_TOO_LARGE",
            title="Model File Too Large",
            message=str(error),
            details={
                "size_bytes": error.size_bytes,
                "max_file_bytes": error.max_bytes,
            },
        )

    if isinstance(error, R2StorageCriticalError):
        api_error(
            status_code=403,
            code="STORAGE_CRITICAL",
            title="Storage Critical — Uploads Disabled",
            message=str(error),
            details={
                "used_bytes": error.used_bytes,
                "new_bytes": error.new_bytes,
                "critical_bytes": error.critical_bytes,
                "quota_bytes": error.quota_bytes,
            },
        )

    if isinstance(error, R2QuotaExceededError):
        api_error(
            status_code=413,
            code="STORAGE_QUOTA_EXCEEDED",
            title="Storage Quota Reached",
            message=str(error),
            details={
                "used_bytes": error.used_bytes,
                "new_bytes": error.new_bytes,
                "quota_bytes": error.quota_bytes,
            },
        )

    if isinstance(error, R2ClassAQuotaExceededError):
        api_error(
            status_code=429,
            code="R2_CLASS_A_QUOTA_EXCEEDED",
            title="R2 Monthly Write Limit Reached",
            message=str(error),
            details={
                "billing_month": error.billing_month,
                "operations_used": error.used,
                "operations_limit": error.limit,
                "operation_class": "A",
            },
        )

    if isinstance(error, R2ClassBQuotaExceededError):
        api_error(
            status_code=429,
            code="R2_CLASS_B_QUOTA_EXCEEDED",
            title="R2 Monthly Read Limit Reached",
            message=str(error),
            details={
                "billing_month": error.billing_month,
                "operations_used": error.used,
                "operations_limit": error.limit,
                "operation_class": "B",
            },
        )