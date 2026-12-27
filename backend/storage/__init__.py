"""
Model metadata and file storage backends.

Cloud mode (MongoDB + R2) when config.use_cloud_storage() is true;
otherwise local JSON + disk .pkl files.
"""

from typing import Any

from ..config import use_cloud_storage
from . import local_files, local_metadata, mongo_metadata, r2_files, r2_usage


class StorageBundle:
    """Metadata and model-file operations for the active backend."""

    def __init__(self, *, mongo_client=None, s3_client=None):
        self._cloud = use_cloud_storage()
        self._mongo = mongo_client
        self._s3 = s3_client

        if self._cloud and (mongo_client is None or s3_client is None):
            raise RuntimeError("Cloud storage requires mongo_client and s3_client.")

    @property
    def is_cloud(self) -> bool:
        return self._cloud

    def create_model_id(self, model_name: str) -> str:
        if self._cloud:
            return mongo_metadata.create_model_id(
                self._mongo,
                model_name,
                lambda model_id: r2_files.model_exists(
                    self._s3, model_id, self._mongo
                ),
            )
        return local_metadata.create_model_id(
            model_name,
            local_files.model_exists,
        )

    def create_metadata(self, **kwargs: Any) -> dict:
        if self._cloud:
            return mongo_metadata.create_metadata(self._mongo, **kwargs)
        return local_metadata.create_metadata(**kwargs)

    def get_metadata(self, model_id: str) -> dict | None:
        if self._cloud:
            return mongo_metadata.get_metadata(self._mongo, model_id)
        return local_metadata.get_metadata(model_id)

    def list_metadata(self) -> list:
        if self._cloud:
            return mongo_metadata.list_metadata(self._mongo)
        return local_metadata.list_metadata()

    def delete_model(self, model_id: str) -> bool:
        if self._cloud:
            meta_deleted = mongo_metadata.delete_metadata(self._mongo, model_id)
            file_deleted = r2_files.delete_model_file(
                self._s3, model_id, self._mongo
            )
            return meta_deleted or file_deleted

        return local_metadata.delete_model(model_id)

    def save_model_file(self, model, model_id: str):
        if self._cloud:
            return r2_files.save_model(self._s3, model, model_id, self._mongo)
        return local_files.save_model(model, model_id)

    def load_model_file(self, model_id: str):
        if self._cloud:
            return r2_files.load_model(self._s3, model_id, self._mongo)
        return local_files.load_model(model_id)

    def delete_model_file_only(self, model_id: str) -> bool:
        if self._cloud:
            return r2_files.delete_model_file(self._s3, model_id, self._mongo)
        return local_files.delete_model_file(model_id)

    def get_r2_usage_report(self) -> dict | None:
        if not self._cloud:
            return None
        return r2_usage.build_usage_report(self._mongo)


def get_storage(mongo_client=None, s3_client=None) -> StorageBundle:
    return StorageBundle(mongo_client=mongo_client, s3_client=s3_client)


def init_cloud_clients():
    """Create MongoDB and R2 clients; ensure indexes. Call at app startup."""
    if not use_cloud_storage():
        return None, None

    from pymongo import MongoClient
    import boto3

    from ..config import (
        MONGODB_URI,
        R2_ACCESS_KEY_ID,
        R2_ENDPOINT_URL,
        R2_SECRET_ACCESS_KEY,
    )

    mongo_client = MongoClient(MONGODB_URI)
    from . import r2_storage_stats

    mongo_metadata.ensure_indexes(mongo_client)
    r2_storage_stats.ensure_indexes(mongo_client)

    s3_client = boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT_URL,
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
    )

    r2_files.total_model_bytes_used(s3_client, mongo_client)

    return mongo_client, s3_client


def close_cloud_clients(mongo_client) -> None:
    if mongo_client is not None:
        mongo_client.close()