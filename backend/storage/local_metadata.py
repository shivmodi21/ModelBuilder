"""Filesystem JSON metadata (models/metadata/*.json)."""

from .. import json_handler


def metadata_exists(model_id: str) -> bool:
    return json_handler.metadata_exists(model_id)


def create_metadata(*args, **kwargs):
    return json_handler.create_metadata(*args, **kwargs)


def get_metadata(model_id: str):
    return json_handler.get_metadata(model_id)


def list_metadata():
    return json_handler.list_metadata()


def delete_model(model_id: str) -> bool:
    return json_handler.delete_model(model_id)


def sanitize_model_id(model_name: str) -> str:
    return json_handler.sanitize_model_id(model_name)


def create_model_id(model_name: str, file_exists) -> str:
    """
    Unique model ID checking metadata and model file presence.

    file_exists: callable(model_id) -> bool for the model file store.
    """
    base_model_id = sanitize_model_id(model_name)
    model_id = base_model_id
    counter = 2

    while metadata_exists(model_id) or file_exists(model_id):
        model_id = f"{base_model_id}_{counter}"
        counter += 1

    return model_id