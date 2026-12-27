"""R2 upload limits and quota errors."""


class R2FileTooLargeError(ValueError):
    def __init__(self, size_bytes: int, max_bytes: int):
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"Model file size ({size_bytes} bytes) exceeds the maximum "
            f"allowed size ({max_bytes} bytes)."
        )


class R2StorageCriticalError(ValueError):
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
            "Storage is in the critical range (7.5 GB or above). "
            "New model uploads are disabled until usage is reduced."
        )


class R2QuotaExceededError(ValueError):
    def __init__(self, used_bytes: int, new_bytes: int, quota_bytes: int):
        self.used_bytes = used_bytes
        self.new_bytes = new_bytes
        self.quota_bytes = quota_bytes
        projected = used_bytes + new_bytes
        super().__init__(
            f"Storage quota exceeded. Current usage is {used_bytes} bytes; "
            f"uploading {new_bytes} bytes would reach {projected} bytes "
            f"against a limit of {quota_bytes} bytes."
        )


class R2ClassAQuotaExceededError(ValueError):
    """Monthly Class A (e.g. PutObject, ListObjects) operations exhausted."""

    def __init__(self, used: int, limit: int, billing_month: str):
        self.used = used
        self.limit = limit
        self.billing_month = billing_month
        super().__init__(
            f"R2 Class A operation limit reached for {billing_month} "
            f"({used} of {limit} operations)."
        )


class R2ClassBQuotaExceededError(ValueError):
    """Monthly Class B (reads: GET, HEAD) operations exhausted."""

    def __init__(self, used: int, limit: int, billing_month: str):
        self.used = used
        self.limit = limit
        self.billing_month = billing_month
        super().__init__(
            f"R2 Class B operation limit reached for {billing_month} "
            f"({used} of {limit} operations)."
        )