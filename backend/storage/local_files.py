"""Local .pkl model files under models/."""

from ..json_handler import get_model_path
from ..run_model import load_saved_model, save_trained_model


def model_exists(model_id: str) -> bool:
    return get_model_path(model_id).exists()


def save_model(model, model_id: str):
    return save_trained_model(model=model, model_id=model_id)


def load_model(model_id: str):
    model_path = get_model_path(model_id)
    return load_saved_model(model_path)


def delete_model_file(model_id: str) -> bool:
    model_path = get_model_path(model_id)
    if not model_path.exists():
        return False
    model_path.unlink()
    return True