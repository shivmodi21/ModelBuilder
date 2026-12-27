"""MongoDB storage quota errors (Atlas M0 / application caps)."""


class MongoFileTooLargeError(ValueError):
    def __init__(self, size_bytes: int, max_bytes: int):
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"Model file size ({size_bytes} bytes) exceeds the maximum "
            f"allowed size ({max_bytes} bytes)."
        )


class MongoStorageCriticalError(ValueError):
    """Storage at critical threshold; new uploads are not allowed."""

    def __init__(
        self,
        used_bytes: int,
        new_bytes: int,
        critical_bytes: int,
        quota_bytes: int,
    ):
        self.used_bytes = used_bytes
        self.new_bytes = new_bytes
        self.critical_bytes = critical_bytes
        self.quota_bytes = quota_bytes
        super().__init__(
            "MongoDB storage is in the critical range. "
            "New model uploads are disabled until usage is reduced."
        )


class MongoQuotaExceededError(ValueError):
    def __init__(self, used_bytes: int, new_bytes: int, quota_bytes: int):
        self.used_bytes = used_bytes
        self.new_bytes = new_bytes
        self.quota_bytes = quota_bytes
        projected = used_bytes + new_bytes
        super().__init__(
            f"MongoDB storage quota exceeded. Current usage is {used_bytes} bytes; "
            f"uploading {new_bytes} bytes would reach {projected} bytes "
            f"against a limit of {quota_bytes} bytes."
        )


class MongoServerStorageQuotaError(ValueError):
    """Raised when MongoDB/Atlas rejects a write due to cluster storage quota."""

    def __init__(self, message: str):
        self.server_message = message
        super().__init__(
            "MongoDB cluster storage is full (Atlas free tier is 512 MB). "
            "Delete unused models or upgrade the cluster before saving again."
        )