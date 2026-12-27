"""
Model metadata and file storage backends.

Cloud mode (MongoDB) when config.use_cloud_storage() is true;
otherwise local JSON + disk .pkl files.
"""

from typing import Any

from ..config import use_cloud_storage
from . import (
    local_files,
    local_metadata,
    mongo_files,
    mongo_metadata,
    mongo_storage_stats,
    mongo_usage,
)


class StorageBundle:
    """Metadata and model-file operations for the active backend."""

    def __init__(self, *, mongo_client=None):
        self._cloud = use_cloud_storage()
        self._mongo = mongo_client

        if self._cloud and mongo_client is None:
            raise RuntimeError("Cloud storage requires mongo_client.")

    @property
    def is_cloud(self) -> bool:
        return self._cloud

    def create_model_id(self, model_name: str) -> str:
        if self._cloud:
            return mongo_metadata.create_model_id(
                self._mongo,
                model_name,
                lambda model_id: mongo_files.model_exists(self._mongo, model_id),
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
            file_deleted = mongo_files.delete_model_file(self._mongo, model_id)
            return meta_deleted or file_deleted

        return local_metadata.delete_model(model_id)

    def save_model_file(self, model, model_id: str):
        if self._cloud:
            return mongo_files.save_model(self._mongo, model, model_id)
        return local_files.save_model(model, model_id)

    def load_model_file(self, model_id: str):
        if self._cloud:
            return mongo_files.load_model(self._mongo, model_id)
        return local_files.load_model(model_id)

    def delete_model_file_only(self, model_id: str) -> bool:
        if self._cloud:
            return mongo_files.delete_model_file(self._mongo, model_id)
        return local_files.delete_model_file(model_id)

    def get_storage_usage_report(self) -> dict | None:
        if not self._cloud:
            return None
        return mongo_usage.build_usage_report(self._mongo)


def get_storage(mongo_client=None) -> StorageBundle:
    return StorageBundle(mongo_client=mongo_client)


def init_cloud_clients():
    """Create MongoDB client, ensure indexes, reconcile usage. Call at app startup."""
    if not use_cloud_storage():
        return None

    from pymongo import MongoClient

    from ..config import MONGODB_URI

    mongo_client = MongoClient(MONGODB_URI)

    mongo_metadata.ensure_indexes(mongo_client)
    mongo_storage_stats.ensure_indexes(mongo_client)
    mongo_storage_stats.reconcile_storage_bytes(mongo_client)

    return mongo_client


def close_cloud_clients(mongo_client) -> None:
    if mongo_client is not None:
        mongo_client.close()