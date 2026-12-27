"""Track R2 bytes and Cloudflare Class A / Class B operation counts in MongoDB."""

from datetime import datetime, timezone

from pymongo import MongoClient
from pymongo.collection import Collection

from ..config import (
    MONGODB_DB_NAME,
    R2_CLASS_A_MONTHLY_LIMIT,
    R2_CLASS_B_MONTHLY_LIMIT,
)
from .r2_limits import R2ClassAQuotaExceededError, R2ClassBQuotaExceededError
from .r2_operation_classes import (
    OPERATION_FIELDS,
    bills_class_a,
    bills_class_b,
    is_free_operation,
)

STATS_DOCUMENT_ID = "r2_storage"
STATS_COLLECTION = "storage_stats"


def _collection(client: MongoClient) -> Collection:
    return client[MONGODB_DB_NAME][STATS_COLLECTION]


def _current_billing_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_indexes(client: MongoClient) -> None:
    _collection(client).create_index("_id")


def _default_stats(billing_month: str | None = None) -> dict:
    return {
        "bytes_used": 0,
        "billing_month": billing_month or _current_billing_month(),
        "class_a_month": 0,
        "class_b_month": 0,
        "free_operations_month": 0,
        "operations": {name: 0 for name in OPERATION_FIELDS},
        "updated_at": None,
    }


def _sync_billing_month(client: MongoClient) -> dict:
    """Reset monthly Class A/B counters when the UTC month changes."""
    collection = _collection(client)
    month = _current_billing_month()
    document = collection.find_one({"_id": STATS_DOCUMENT_ID})

    if document is None:
        document = {"_id": STATS_DOCUMENT_ID, **_default_stats(month)}
        collection.insert_one(document)
        return document

    if document.get("billing_month") == month:
        return document

    collection.update_one(
        {"_id": STATS_DOCUMENT_ID},
        {
            "$set": {
                "billing_month": month,
                "class_a_month": 0,
                "class_b_month": 0,
                "free_operations_month": 0,
                "updated_at": _now_iso(),
            },
        },
    )
    return collection.find_one({"_id": STATS_DOCUMENT_ID}) or _default_stats(month)


def assert_operation_allowed(client: MongoClient, operation: str) -> None:
    if operation not in OPERATION_FIELDS or is_free_operation(operation):
        return

    document = _sync_billing_month(client)
    billing_month = document.get("billing_month", _current_billing_month())

    if bills_class_a(operation):
        used = int(document.get("class_a_month", 0))
        if used >= R2_CLASS_A_MONTHLY_LIMIT:
            raise R2ClassAQuotaExceededError(
                used,
                R2_CLASS_A_MONTHLY_LIMIT,
                billing_month,
            )
        return

    if bills_class_b(operation):
        used = int(document.get("class_b_month", 0))
        if used >= R2_CLASS_B_MONTHLY_LIMIT:
            raise R2ClassBQuotaExceededError(
                used,
                R2_CLASS_B_MONTHLY_LIMIT,
                billing_month,
            )


def record_operation(
    client: MongoClient,
    operation: str,
    *,
    bytes_delta: int = 0,
) -> None:
    if operation not in OPERATION_FIELDS:
        return

    _sync_billing_month(client)
    inc_fields: dict[str, int] = {f"operations.{operation}": 1}

    if is_free_operation(operation):
        inc_fields["free_operations_month"] = 1
    elif bills_class_a(operation):
        inc_fields["class_a_month"] = 1
    elif bills_class_b(operation):
        inc_fields["class_b_month"] = 1

    if bytes_delta:
        inc_fields["bytes_used"] = bytes_delta

    _collection(client).update_one(
        {"_id": STATS_DOCUMENT_ID},
        {
            "$inc": inc_fields,
            "$set": {
                "updated_at": _now_iso(),
                "billing_month": _current_billing_month(),
            },
            "$setOnInsert": {
                "bytes_used": 0,
                "class_a_month": 0,
                "class_b_month": 0,
                "free_operations_month": 0,
                "operations": {name: 0 for name in OPERATION_FIELDS},
            },
        },
        upsert=True,
    )


def get_stats(client: MongoClient) -> dict:
    document = _sync_billing_month(client)
    if not document:
        return _default_stats()

    operations = document.get("operations") or {}
    return {
        "bytes_used": int(document.get("bytes_used", 0)),
        "billing_month": document.get("billing_month"),
        "class_a_month": int(document.get("class_a_month", 0)),
        "class_a_limit": R2_CLASS_A_MONTHLY_LIMIT,
        "class_b_month": int(document.get("class_b_month", 0)),
        "class_b_limit": R2_CLASS_B_MONTHLY_LIMIT,
        "free_operations_month": int(document.get("free_operations_month", 0)),
        "operations": {name: int(operations.get(name, 0)) for name in OPERATION_FIELDS},
        "updated_at": document.get("updated_at"),
    }


def set_bytes_used(client: MongoClient, bytes_used: int) -> None:
    _sync_billing_month(client)
    _collection(client).update_one(
        {"_id": STATS_DOCUMENT_ID},
        {
            "$set": {
                "bytes_used": max(0, int(bytes_used)),
                "updated_at": _now_iso(),
                "billing_month": _current_billing_month(),
            },
            "$setOnInsert": {
                "class_a_month": 0,
                "class_b_month": 0,
                "free_operations_month": 0,
                "operations": {name: 0 for name in OPERATION_FIELDS},
            },
        },
        upsert=True,
    )