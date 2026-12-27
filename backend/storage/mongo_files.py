"""MongoDB GridFS storage for serialized model (.pkl) pipelines."""

from io import BytesIO

import joblib
from gridfs import GridFS
from gridfs.errors import NoFile
from pymongo import MongoClient

from ..config import (
    MONGODB_DB_NAME,
    MONGODB_MAX_MODEL_FILE_BYTES,
    MONGODB_MODEL_FILES_BUCKET,
    model_storage_key,
)
from ..json_handler import sanitize_model_id
from . import mongo_storage_stats, mongo_usage
from .mongo_limits import MongoFileTooLargeError
from .mongo_server_errors import raise_if_storage_quota


def _gridfs(client: MongoClient) -> GridFS:
    return GridFS(client[MONGODB_DB_NAME], collection=MONGODB_MODEL_FILES_BUCKET)


def total_model_bytes_used(client: MongoClient) -> int:
    """Sum GridFS file lengths (model binaries only)."""
    total = 0
    for grid_file in _gridfs(client).find():
        total += int(grid_file.length)
    return total


def model_exists(client: MongoClient, model_id: str) -> bool:
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)
    return _gridfs(client).exists({"filename": key})


def _enforce_upload_limits(client: MongoClient, payload_size: int) -> None:
    if payload_size > MONGODB_MAX_MODEL_FILE_BYTES:
        raise MongoFileTooLargeError(payload_size, MONGODB_MAX_MODEL_FILE_BYTES)

    stats = mongo_storage_stats.get_stats(client)
    mongo_usage.uploads_allowed_at_bytes(stats["bytes_used"], payload_size)


def save_model(client: MongoClient, model, model_id: str) -> str:
    """Serialize pipeline to GridFS. Returns storage key."""
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)

    if model_exists(client, model_id):
        raise FileExistsError(f"Model '{model_id}' already exists.")

    buffer = BytesIO()
    joblib.dump(model, buffer)
    payload = buffer.getvalue()
    payload_size = len(payload)

    _enforce_upload_limits(client, payload_size)

    try:
        file_id = _gridfs(client).put(
            payload,
            filename=key,
            content_type="application/octet-stream",
            metadata={"model_id": model_id, "size_bytes": payload_size},
        )
    except Exception as error:
        raise_if_storage_quota(error)
        mongo_storage_stats.reconcile_storage_bytes(client)
        raise

    if not file_id:
        raise RuntimeError("Failed to store model file in MongoDB.")

    mongo_storage_stats.record_bytes_delta(client, payload_size)
    return key


def load_model(client: MongoClient, model_id: str):
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)

    try:
        grid_in = _gridfs(client).get_last_version(filename=key)
    except NoFile as error:
        raise FileNotFoundError(f"Model file not found: {key}") from error

    body = grid_in.read()
    return joblib.load(BytesIO(body))


def delete_model_file(client: MongoClient, model_id: str) -> bool:
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)
    fs = _gridfs(client)

    try:
        grid_file = fs.get_last_version(filename=key)
    except NoFile:
        return False

    size_bytes = int(grid_file.length)
    fs.delete(grid_file._id)
    mongo_storage_stats.record_bytes_delta(client, -size_bytes)
    return True