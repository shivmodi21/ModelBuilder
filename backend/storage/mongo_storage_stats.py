"""Track total MongoDB model storage bytes (metadata + .pkl files)."""

from datetime import datetime, timezone

import bson
from gridfs import GridFS
from pymongo import MongoClient
from pymongo.collection import Collection

from ..config import (
    MONGODB_DB_NAME,
    MONGODB_METADATA_COLLECTION,
    MONGODB_MODEL_FILES_BUCKET,
)

STATS_DOCUMENT_ID = "mongo_storage"
STATS_COLLECTION = "storage_stats"


def _stats_collection(client: MongoClient) -> Collection:
    return client[MONGODB_DB_NAME][STATS_COLLECTION]


def _metadata_collection(client: MongoClient) -> Collection:
    return client[MONGODB_DB_NAME][MONGODB_METADATA_COLLECTION]


def _gridfs(client: MongoClient) -> GridFS:
    return GridFS(client[MONGODB_DB_NAME], collection=MONGODB_MODEL_FILES_BUCKET)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_indexes(client: MongoClient) -> None:
    _stats_collection(client).create_index("_id")


def _default_stats() -> dict:
    return {
        "bytes_used": 0,
        "updated_at": None,
    }


def estimate_document_bytes(document: dict) -> int:
    """BSON-encoded size for quota checks (excludes MongoDB `_id`)."""
    payload = {key: value for key, value in document.items() if key != "_id"}
    return len(bson.BSON.encode(payload))


def get_stats(client: MongoClient) -> dict:
    document = _stats_collection(client).find_one({"_id": STATS_DOCUMENT_ID})
    if not document:
        return _default_stats()
    return {
        "bytes_used": int(document.get("bytes_used", 0)),
        "updated_at": document.get("updated_at"),
    }


def set_bytes_used(client: MongoClient, bytes_used: int) -> None:
    _stats_collection(client).update_one(
        {"_id": STATS_DOCUMENT_ID},
        {
            "$set": {
                "bytes_used": max(0, int(bytes_used)),
                "updated_at": _now_iso(),
            },
            "$setOnInsert": _default_stats(),
        },
        upsert=True,
    )


def record_bytes_delta(client: MongoClient, delta: int) -> None:
    if not delta:
        return
    _stats_collection(client).update_one(
        {"_id": STATS_DOCUMENT_ID},
        {
            "$inc": {"bytes_used": int(delta)},
            "$set": {"updated_at": _now_iso()},
            "$setOnInsert": _default_stats(),
        },
        upsert=True,
    )


def reconcile_storage_bytes(client: MongoClient) -> int:
    """Recompute usage from metadata documents and GridFS model files."""
    meta_bytes = 0
    for document in _metadata_collection(client).find({}):
        stored = document.get("content_bytes")
        if stored is not None:
            meta_bytes += int(stored)
        else:
            meta_bytes += estimate_document_bytes(document)

    pkl_bytes = 0
    for grid_file in _gridfs(client).find():
        pkl_bytes += int(grid_file.length)

    total = meta_bytes + pkl_bytes
    set_bytes_used(client, total)
    return total