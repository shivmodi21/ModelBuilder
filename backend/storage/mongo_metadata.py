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

    try:
        _collection(client).insert_one(metadata)
    except DuplicateKeyError as error:
        raise FileExistsError(f"Metadata for model '{model_id}' already exists.") from error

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
    result = _collection(client).delete_one({"model_id": model_id})
    return result.deleted_count > 0


def create_model_id(client: MongoClient, model_name: str, file_exists) -> str:
    base_model_id = sanitize_model_id(model_name)
    model_id = base_model_id
    counter = 2

    while metadata_exists(client, model_id) or file_exists(model_id):
        model_id = f"{base_model_id}_{counter}"
        counter += 1

    return model_id