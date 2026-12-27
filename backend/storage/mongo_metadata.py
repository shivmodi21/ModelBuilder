"""MongoDB-backed model metadata."""

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from ..config import (
    MONGODB_DB_NAME,
    MONGODB_METADATA_COLLECTION,
    model_storage_key,
)
from ..json_handler import sanitize_model_id
from . import mongo_storage_stats, mongo_usage
from .mongo_server_errors import raise_if_storage_quota


def _collection(client: MongoClient) -> Collection:
    return client[MONGODB_DB_NAME][MONGODB_METADATA_COLLECTION]


def ensure_indexes(client: MongoClient) -> None:
    collection = _collection(client)
    collection.create_index([("model_id", ASCENDING)], unique=True)


def metadata_exists(client: MongoClient, model_id: str) -> bool:
    model_id = sanitize_model_id(model_id)
    return _collection(client).find_one({"model_id": model_id}, {"_id": 1}) is not None


def create_metadata(
    client: MongoClient,
    *,
    model_name: str,
    model_file: str,
    model: dict,
    features: list,
    target: dict,
    imbalance: dict,
    metrics: dict | None = None,
    model_id: str | None = None,
):
    model_id = model_id or sanitize_model_id(model_name)

    if metadata_exists(client, model_id):
        raise FileExistsError(f"Metadata for model '{model_id}' already exists.")

    metadata = {
        "model_id": model_id,
        "model_name": model_name.strip(),
        "model_file": model_file,
        "storage_key": model_storage_key(model_id),
        "model": model,
        "task": "binary_classification",
        "features": features,
        "target": target,
        "imbalance": imbalance,
        "metrics": metrics or {},
        "deletable": True,
    }

    metadata["content_bytes"] = 0
    content_bytes = mongo_storage_stats.estimate_document_bytes(metadata)
    metadata["content_bytes"] = content_bytes
    content_bytes = mongo_storage_stats.estimate_document_bytes(metadata)
    metadata["content_bytes"] = content_bytes

    stats = mongo_storage_stats.get_stats(client)
    mongo_usage.uploads_allowed_at_bytes(stats["bytes_used"], content_bytes)

    try:
        _collection(client).insert_one(metadata)
    except DuplicateKeyError as error:
        raise FileExistsError(f"Metadata for model '{model_id}' already exists.") from error
    except Exception as error:
        raise_if_storage_quota(error)
        mongo_storage_stats.reconcile_storage_bytes(client)
        raise

    mongo_storage_stats.record_bytes_delta(client, content_bytes)
    return metadata


def get_metadata(client: MongoClient, model_id: str) -> dict | None:
    model_id = sanitize_model_id(model_id)
    document = _collection(client).find_one({"model_id": model_id}, {"_id": 0})
    return document


def list_metadata(client: MongoClient) -> list:
    cursor = _collection(client).find({}, {"_id": 0}).sort("model_id", ASCENDING)
    return list(cursor)


def delete_metadata(client: MongoClient, model_id: str) -> bool:
    model_id = sanitize_model_id(model_id)
    collection = _collection(client)
    document = collection.find_one({"model_id": model_id})
    if document is None:
        return False

    result = collection.delete_one({"model_id": model_id})
    if result.deleted_count:
        stored = document.get("content_bytes")
        if stored is not None:
            mongo_storage_stats.record_bytes_delta(client, -int(stored))
        else:
            mongo_storage_stats.reconcile_storage_bytes(client)
    return result.deleted_count > 0


def create_model_id(client: MongoClient, model_name: str, file_exists) -> str:
    base_model_id = sanitize_model_id(model_name)
    model_id = base_model_id
    counter = 2

    while metadata_exists(client, model_id) or file_exists(model_id):
        model_id = f"{base_model_id}_{counter}"
        counter += 1

    return model_id