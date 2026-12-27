"""Detect MongoDB/Atlas failures caused by storage quota exhaustion."""

from pymongo.errors import OperationFailure

from .mongo_limits import MongoServerStorageQuotaError

_STORAGE_QUOTA_HINTS = (
    "space quota",
    "over your space",
    "out of disk space",
    "quota exceeded",
    "cannot create a new collection",
    "only 512 mb",
)


def is_storage_quota_failure(error: BaseException) -> bool:
    if not isinstance(error, OperationFailure):
        return False

    text = str(error).lower()
    if any(hint in text for hint in _STORAGE_QUOTA_HINTS):
        return True

    code = getattr(error, "code", None)
    return code in {14031, 8000, 10334}


def raise_if_storage_quota(error: BaseException) -> None:
    if is_storage_quota_failure(error):
        raise MongoServerStorageQuotaError(str(error)) from error