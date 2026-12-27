"""Cloudflare R2 model file storage (S3-compatible API)."""

from io import BytesIO

import joblib
from botocore.exceptions import ClientError
from pymongo import MongoClient

from ..config import (
    R2_BUCKET_NAME,
    R2_MAX_MODEL_FILE_BYTES,
    R2_MODELS_KEY_PREFIX,
    model_storage_key,
)
from ..json_handler import sanitize_model_id
from .r2_limits import R2FileTooLargeError
from . import r2_storage_stats
from . import r2_usage

_MODEL_PREFIX = R2_MODELS_KEY_PREFIX


def _head_object(s3_client, key: str, mongo_client: MongoClient | None):
    if mongo_client is not None:
        r2_storage_stats.assert_operation_allowed(mongo_client, "head_object")
    response = s3_client.head_object(Bucket=R2_BUCKET_NAME, Key=key)
    if mongo_client is not None:
        r2_storage_stats.record_operation(mongo_client, "head_object")
    return response


def _get_object(s3_client, key: str, mongo_client: MongoClient | None):
    if mongo_client is not None:
        r2_storage_stats.assert_operation_allowed(mongo_client, "get_object")
    response = s3_client.get_object(Bucket=R2_BUCKET_NAME, Key=key)
    if mongo_client is not None:
        r2_storage_stats.record_operation(mongo_client, "get_object")
    return response


def _put_object(s3_client, key: str, body: bytes, mongo_client: MongoClient | None):
    if mongo_client is not None:
        r2_storage_stats.assert_operation_allowed(mongo_client, "put_object")
    s3_client.put_object(
        Bucket=R2_BUCKET_NAME,
        Key=key,
        Body=body,
        ContentType="application/octet-stream",
    )
    if mongo_client is not None:
        r2_storage_stats.record_operation(
            mongo_client,
            "put_object",
            bytes_delta=len(body),
        )


def _delete_object(s3_client, key: str, mongo_client: MongoClient | None, size_bytes: int = 0):
    # DeleteObject is a free R2 operation (no Class A/B quota check).
    s3_client.delete_object(Bucket=R2_BUCKET_NAME, Key=key)
    if mongo_client is not None:
        r2_storage_stats.record_operation(
            mongo_client,
            "delete_object",
            bytes_delta=-size_bytes if size_bytes else 0,
        )


def total_model_bytes_used(s3_client, mongo_client: MongoClient | None) -> int:
    """Sum sizes of all objects under the models/ prefix."""
    total = 0
    paginator = s3_client.get_paginator("list_objects_v2")
    page_iterator = iter(
        paginator.paginate(Bucket=R2_BUCKET_NAME, Prefix=_MODEL_PREFIX)
    )

    while True:
        if mongo_client is not None:
            r2_storage_stats.assert_operation_allowed(mongo_client, "list_objects")
        try:
            page = next(page_iterator)
        except StopIteration:
            break
        if mongo_client is not None:
            r2_storage_stats.record_operation(mongo_client, "list_objects")

        for item in page.get("Contents", []):
            total += int(item.get("Size", 0))

    if mongo_client is not None:
        r2_storage_stats.set_bytes_used(mongo_client, total)

    return total


def model_exists(s3_client, model_id: str, mongo_client: MongoClient | None = None) -> bool:
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)
    try:
        _head_object(s3_client, key, mongo_client)
        return True
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def _enforce_upload_limits(
    s3_client,
    mongo_client: MongoClient | None,
    payload_size: int,
) -> None:
    if payload_size > R2_MAX_MODEL_FILE_BYTES:
        raise R2FileTooLargeError(payload_size, R2_MAX_MODEL_FILE_BYTES)

    used_bytes = total_model_bytes_used(s3_client, mongo_client)
    r2_usage.uploads_allowed_at_bytes(used_bytes, payload_size)


def save_model(
    s3_client,
    model,
    model_id: str,
    mongo_client: MongoClient | None = None,
) -> str:
    """
    Serialize pipeline to R2. Returns storage key.
    """
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)

    if model_exists(s3_client, model_id, mongo_client):
        raise FileExistsError(f"Model '{model_id}' already exists.")

    buffer = BytesIO()
    joblib.dump(model, buffer)
    payload = buffer.getvalue()
    payload_size = len(payload)

    _enforce_upload_limits(s3_client, mongo_client, payload_size)

    try:
        _put_object(s3_client, key, payload, mongo_client)
    except Exception:
        if mongo_client is not None:
            total_model_bytes_used(s3_client, mongo_client)
        raise

    return key


def load_model(s3_client, model_id: str, mongo_client: MongoClient | None = None):
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)

    try:
        response = _get_object(s3_client, key, mongo_client)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code in {"404", "NoSuchKey", "NotFound"}:
            raise FileNotFoundError(f"Model file not found: {key}") from error
        raise

    body = response["Body"].read()
    return joblib.load(BytesIO(body))


def delete_model_file(
    s3_client,
    model_id: str,
    mongo_client: MongoClient | None = None,
) -> bool:
    model_id = sanitize_model_id(model_id)
    key = model_storage_key(model_id)

    size_bytes = 0
    try:
        head = _head_object(s3_client, key, mongo_client)
        size_bytes = int(head.get("ContentLength", 0))
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise

    _delete_object(s3_client, key, mongo_client, size_bytes=size_bytes)
    return True