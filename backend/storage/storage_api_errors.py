"""Map MongoDB storage limit exceptions to HTTP API errors."""

from ..error_handler import api_error, storage_api_error
from .mongo_limits import (
    MongoFileTooLargeError,
    MongoQuotaExceededError,
    MongoServerStorageQuotaError,
    MongoStorageCriticalError,
)

STORAGE_LIMIT_ERRORS = (
    MongoFileTooLargeError,
    MongoStorageCriticalError,
    MongoQuotaExceededError,
    MongoServerStorageQuotaError,
)


def handle_storage_exception(error: Exception, *, code: str, title: str) -> None:
    """Raise structured API errors for storage limits or generic failures."""
    if isinstance(error, STORAGE_LIMIT_ERRORS):
        raise_storage_limit_api_error(error)
    storage_api_error(code=code, title=title, error=error)


def raise_storage_limit_api_error(error: Exception) -> None:
    if isinstance(error, MongoFileTooLargeError):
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

    if isinstance(error, MongoStorageCriticalError):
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

    if isinstance(error, MongoQuotaExceededError):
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

    if isinstance(error, MongoServerStorageQuotaError):
        api_error(
            status_code=507,
            code="MONGODB_STORAGE_EXHAUSTED",
            title="MongoDB Storage Full",
            message=str(error),
            details={"server_message": error.server_message},
        )