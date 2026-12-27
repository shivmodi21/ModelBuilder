import json
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from io import BytesIO

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION,
)

from .run_model import (
    train_model,
    predict,
)

from .storage import (
    close_cloud_clients,
    get_storage,
    init_cloud_clients,
)
from .storage.storage_api_errors import (
    STORAGE_LIMIT_ERRORS,
    handle_storage_exception,
    raise_storage_limit_api_error,
)

from .dataset_analysis import analyze_dataset
from .validate_dataset import validate_dataset
from .error_handler import api_error, storage_api_error


# =========================================================
# TEMPORARY TRAINING STORAGE
# =========================================================

trained_models = {}


@asynccontextmanager
async def lifespan(application: FastAPI):
    mongo_client = init_cloud_clients()
    application.state.mongo_client = mongo_client
    application.state.storage = get_storage(mongo_client)
    yield
    close_cloud_clients(mongo_client)


# =========================================================
# APPLICATION
# =========================================================

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# ROOT
# =========================================================

# @app.get("/")
# def root():

#     return {
#         "message":
#             "ML Model Builder API is running."
#     }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/api/health")
def health_check():

    return {
        "status": "ok"
    }


# =========================================================
# GET AVAILABLE MODELS
# =========================================================

@app.get("/api/models")
def get_models():

    try:
        models = app.state.storage.list_metadata()
    except Exception as error:
        storage_api_error(
            code="STORAGE_LIST_FAILED",
            title="Unable to Load Models",
            error=error,
        )

    payload = {"models": models}
    usage_report = app.state.storage.get_storage_usage_report()
    if usage_report is not None:
        payload["usage"] = usage_report["usage"]
        payload["usage_alerts"] = usage_report["alerts"]

    return payload


@app.get("/api/storage/usage")
def storage_usage():
    report = app.state.storage.get_storage_usage_report()
    if report is None:
        return {
            "cloud": False,
            "usage": None,
            "usage_alerts": [],
        }

    return {
        "cloud": True,
        **report,
    }


# =========================================================
# GET SINGLE MODEL METADATA
# =========================================================

@app.get("/api/models/{model_id}")
def get_model(model_id: str):

    try:
        metadata = app.state.storage.get_metadata(model_id)
    except Exception as error:
        storage_api_error(
            code="STORAGE_METADATA_READ_FAILED",
            title="Unable to Read Model Metadata",
            error=error,
        )

    if metadata is None:
        api_error(
            status_code=404,
            code='MODEL_NOT_FOUND',
            title='Model Not Found',
            message=f"Model '{model_id}' could not be found."
        )

    return metadata

# =========================================================
# DELETE MODEL
# =========================================================

@app.delete("/api/models/{model_id}")
def delete_saved_model(model_id: str):

    try:
        deleted = app.state.storage.delete_model(model_id)
    except Exception as error:
        handle_storage_exception(
            error,
            code="STORAGE_DELETE_FAILED",
            title="Unable to Delete Model",
        )

    if not deleted:
        api_error(
            status_code=404,
            code='MODEL_NOT_FOUND',
            title='Model Not Found',
            message=f"Model '{model_id}' could not be found."
        )

    return {
        "success": True,
        "message": f"Model '{model_id}' deleted."
    }

# =========================================================
# ANALYZE DATASET
# =========================================================

@app.post("/api/analyze-dataset")
async def analyze_training_dataset(csv_file: UploadFile = File(...),):
    # Validate file
    if not csv_file or not csv_file.filename:
        api_error(
            status_code=400,
            code='CSV_NOT_UPLOADED',
            title="CSV File Required",
            message="Upload a CSV file to continue.",
        )
    elif not csv_file.filename.lower().endswith(".csv"):
        api_error(
            status_code=400,
            code='INVALID_FILE_TYPE',
            title="Invalid File Type",
            message="Upload a CSV file. The selected file is not a CSV file.",
        )

    # Read CSV
    try:
        contents = await csv_file.read()
        dataframe = pd.read_csv(BytesIO(contents))
    except Exception as error:
        api_error(
            status_code=400,
            code="CSV_READ_FAILED",
            title="Unable to Read CSV",
            message=str(error)
        )

    # Analyze CSV
    try:
        analysis_result = analyze_dataset(dataframe)
    except ValueError as error:
        api_error(
            status_code=400,
            code="CSV_READ_FAILED",
            title="Unable to Read CSV",
            message=str(error)
        )

    except Exception as error:
        api_error(
            status_code=500,
            code="DATA_ANALYSIS_FAILED",
            title="Dataset Analysis Failed",
            message=str(error)
        )

    # Return raw analysis JSON
    return {
        "success": True,
        "filename": csv_file.filename,
        "analysis": analysis_result,
    }


# =========================================================
# VALIDATE DATASET
# =========================================================

@app.post("/api/validate-dataset")
async def validate_training_dataset(
    model_name: str = Form(...),
    csv_file: UploadFile = File(...),
    fields: str = Form(...),
    target: str = Form(...),
    model: str = Form(...),
    imbalance: str = Form(...),
):
    # Validate file type
    if not csv_file or not csv_file.filename:
        api_error(
            status_code=400,
            code="CSV_NOT_UPLOADED",
            title="CSV File Required",
            message="Upload a CSV file to continue."
        )
    elif not csv_file.filename.lower().endswith(".csv"):
        api_error(
            status_code=400,
            code="INVALID_FILE_TYPE",
            title="Invalid File Type",
            message="Upload a CSV file. The selected file is not a CSV file."
        )

    # Read CSV
    try:
        contents = await csv_file.read()
        dataframe = pd.read_csv(BytesIO(contents))
    except Exception as error:
        api_error(
            status_code=400,
            code="CSV_READ_FAILED",
            title="Unable to Read CSV",
            message=str(error)
        )

    # Parse fields JSON
    try:
        fields_data = json.loads(fields)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_FIELDS_JSON",
            title="Invalid Input Configuration",
            message="The input field configuration could not be read.",
        )

    if not isinstance(fields_data, list):
        api_error(
            status_code=400,
            code="INVALID_FIELDS_FORMAT",
            title="Invalid Input Configuration",
            message="The input field configuration must be provided as a list of fields."
        )

    # Parse target JSON
    try:
        target_data = json.loads(target)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_TARGET_FORMAT",
            title="Invalid Target Configuration",
            message="The target configuration is not valid JSON.",
        )

    if not isinstance(target_data, dict):
        api_error(
            status_code=400,
            code="INVALID_TARGET_FORMAT",
            title="Invalid Target Configuration",
            message="Target configuration must be a JSON object.",
        )

    # Parse imbalance JSON
    try:
        imbalance_data = json.loads(imbalance)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_IMBALANCE_FORMAT",
            title="Invalid Imbalance Configuration",
            message="The imbalance configuration is not valid JSON.",
        )

    if not isinstance(imbalance_data, dict):
        api_error(
            status_code=400,
            code="INVALID_IMBALANCE_FORMAT",
            title="Invalid Imbalance Configuration",
            message="Imbalance configuration must be a JSON object.",
        )

    # Parse model JSON
    try:
        model_data = json.loads(model)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_MODEL_FORMAT",
            title="Invalid Model Configuration",
            message="The model configuration is not valid JSON.",
        )

    if not isinstance(model_data, dict):
        api_error(
            status_code=400,
            code="INVALID_MODEL_FORMAT",
            title="Invalid Model Configuration",
            message="Model configuration must be a JSON object.",
        )

    # Validate configuration + dataset
    try:
        validation_result = validate_dataset(
            dataframe=dataframe,
            fields=fields_data,
            target=target_data,
            model=model_data,
            imbalance=imbalance_data
        )

        validation_result["message"] = "Dataset is valid for training."
        validation_result["model_name"] = model_name.strip()
        validation_result["model_type"] = model_data["type"]

    except HTTPException:
        raise

    except Exception as error:
        api_error(
            status_code=500,
            code='DATA_VALIDATION_FAILED',
            title='Dataset Validation Failed',
            message=str(error)
        )

    # Return result
    return validation_result

# =========================================================
# TRAIN MODEL
# =========================================================

@app.post("/api/train")
async def train_endpoint(
    model_name: str = Form(...),
    csv_file: UploadFile = File(...),
    fields: str = Form(...),
    target: str = Form(...),
    model: str = Form(...),
    imbalance: str = Form(...),
):
    # 1. Validate CSV file
    if not csv_file or not csv_file.filename:
        api_error(
            status_code=400,
            code="CSV_NOT_UPLOADED",
            title="CSV File Required",
            message="Upload a CSV file to continue."
        )
    elif not csv_file.filename.lower().endswith(".csv"):
        api_error(
            status_code=400,
            code="INVALID_FILE_TYPE",
            title="Invalid File Type",
            message="Upload a CSV file. The selected file is not a CSV file."
        )

    # 2. Read CSV
    try:
        contents = await csv_file.read()
        dataframe = pd.read_csv(BytesIO(contents))
    except Exception as error:
        api_error(
            status_code=400,
            code="CSV_READ_FAILED",
            title="Unable to Read CSV",
            message=str(error)
        )

    # 3. Parse user-defined fields
    try:
        fields_data = json.loads(fields)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_FIELDS_JSON",
            title="Invalid Input Configuration",
            message="The input field configuration could not be read."
        )

    if not isinstance(fields_data, list):
        api_error(
            status_code=400,
            code="INVALID_FIELDS_FORMAT",
            title="Invalid Input Configuration",
            message="The input field configuration must be provided as a list of fields."
        )

    try:
        target_data = json.loads(target)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_TARGET_FORMAT",
            title="Invalid Target Configuration",
            message="The target configuration is not valid JSON.",
        )

    if not isinstance(target_data, dict):
        api_error(
            status_code=400,
            code="INVALID_TARGET_FORMAT",
            title="Invalid Target Configuration",
            message="Target configuration must be a JSON object.",
        )

    # Parse imbalance configuration
    try:
        imbalance_data = json.loads(imbalance)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_IMBALANCE_FORMAT",
            title="Invalid Imbalance Configuration",
            message="The imbalance configuration is not valid JSON.",
        )

    if not isinstance(imbalance_data, dict):
        api_error(
            status_code=400,
            code="INVALID_IMBALANCE_FORMAT",
            title="Invalid Imbalance Configuration",
            message="Imbalance configuration must be a JSON object.",
        )

    # Parse model configuration
    try:
        model_data = json.loads(model)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_MODEL_FORMAT",
            title="Invalid Model Configuration",
            message="The model configuration is not valid JSON.",
        )

    if not isinstance(model_data, dict):
        api_error(
            status_code=400,
            code="INVALID_MODEL_FORMAT",
            title="Invalid Model Configuration",
            message="Model configuration must be a JSON object.",
        )

    # 4. Validate dataset
    try:
        validation_result = validate_dataset(
            dataframe=dataframe,
            fields=fields_data,
            target=target_data,
            model=model_data,
            imbalance=imbalance_data,
        )
    except HTTPException:
        # Preserve structured validation errors for the frontend.
        raise
    except Exception as error:
        api_error(
            status_code=500,
            code='DATA_VALIDATION_FAILED',
            title='Dataset Validation Failed',
            message=str(error)
        )

    # 5. Get enriched fields
    #
    # These now contain:
    #   name
    #   nature
    #   feature_engineering
    #   options (categorical)
    features = validation_result["features"]

    # 6. Train model
    try:
        training_result = train_model(
            dataframe=dataframe,
            fields=features,
            target=target_data,
            model=model_data,
            imbalance=imbalance_data,
        )

    except ValueError as error:
        api_error(
            status_code=400,
            code="TRAINING_INPUT_INVALID",
            title="Training Could Not Start",
            message=str(error)
        )

    except Exception as error:
        api_error(
            status_code=500,
            code='MODEL_TRAINING_FAILED',
            title='Model Training Failed',
            message=str(error)
        )


    training_id = str(uuid.uuid4())
    target_data["target_classes"] = training_result["target_classes"]

    trained_models[training_id] = {
        "model_name": model_name.strip(),
        "model": model_data,
        "features": features,
        "target": target_data,
        "imbalance": imbalance_data,
        "model_pipeline": training_result["model_pipeline"],
        "metrics": training_result["metrics"],
    }

    return {
        "success": True,
        "message": "Model trained successfully.",
        "training_id": training_id,
        "model_name": model_name.strip(),
        "model_type": model_data["type"],
        "metrics": training_result["metrics"],
        "train_rows": training_result["train_rows"],
        "validation_rows": training_result["validation_rows"],
        "test_rows": training_result["test_rows"],
    }

# =========================================================
# SAVE TRAINED MODEL
# =========================================================

@app.post("/api/save-model")
async def save_model_endpoint(training_id: str = Form(...),):

    # Check training session
    if training_id not in trained_models:
        api_error(
            status_code=404,
            code='TRAINING_SESSION_NOT_FOUND',
            title='Training Session Not Found',
            message="The temporary training session is no longer available. Train the model again before saving it"
        )

    training = trained_models[training_id]
    storage = app.state.storage

    # Create model ID
    try:
        model_id = storage.create_model_id(training["model_name"])
    except ValueError as error:
        api_error(
            status_code=400,
            code="MODEL_NAME_INVALID",
            title="Invalid Model Name",
            message=str(error)
        )
    except Exception as error:
        storage_api_error(
            code="STORAGE_RESERVE_ID_FAILED",
            title="Unable to Reserve Model ID",
            error=error,
        )

    model_file = f"{model_id}.pkl"

    # Save model
    try:
        storage.save_model_file(model=training["model_pipeline"], model_id=model_id)
    except FileExistsError as error:
        api_error(
            status_code=409,
            code="MODEL_ALREADY_EXISTS",
            title="Model Already Exists",
            message=str(error)
        )
    except STORAGE_LIMIT_ERRORS as error:
        raise_storage_limit_api_error(error)
    except Exception as error:
        api_error(
            status_code=500,
            code="MODEL_SAVE_FAILED",
            title="Unable to Save Model",
            message=str(error)
        )

    # Save metadata
    try:
        metadata = storage.create_metadata(
            model_name=training["model_name"],
            model_file=model_file,
            model=training["model"],
            features=training["features"],
            target=training["target"],
            imbalance=training["imbalance"],
            metrics=training["metrics"],
            model_id=model_id,
        )
    except ValueError as error:
        storage.delete_model_file_only(model_id)
        api_error(
            status_code=400,
            code="MODEL_METADATA_INVALID",
            title="Invalid Model Metadata",
            message=str(error),
        )
    except FileExistsError as error:
        storage.delete_model_file_only(model_id)
        api_error(
            status_code=409,
            code="MODEL_METADATA_ALREADY_EXISTS",
            title="Model Metadata Already Exists",
            message=str(error)
        )
    except STORAGE_LIMIT_ERRORS as error:
        storage.delete_model_file_only(model_id)
        raise_storage_limit_api_error(error)
    except Exception as error:
        storage.delete_model_file_only(model_id)
        handle_storage_exception(
            error,
            code="MODEL_METADATA_SAVE_FAILED",
            title="Unable to Save Model Metadata",
        )

    # Remove temporary training object
    del trained_models[training_id]

    response = {
        "success": True,
        "message": "Model saved successfully.",
        "model": metadata,
    }
    usage_report = storage.get_storage_usage_report()
    if usage_report is not None:
        response["usage"] = usage_report["usage"]
        response["usage_alerts"] = usage_report["alerts"]
    return response


# =========================================================
# PREDICT
# =========================================================

@app.post("/api/predict")
async def predict_endpoint(model_id: str = Form(...), input_data: str = Form(...),):
    storage = app.state.storage

    # Get model metadata
    try:
        metadata = storage.get_metadata(model_id)
    except Exception as error:
        storage_api_error(
            code="STORAGE_METADATA_READ_FAILED",
            title="Unable to Read Model Metadata",
            error=error,
        )

    if metadata is None:
        api_error(
            status_code=404,
            code="MODEL_NOT_FOUND",
            title="Model Not Found",
            message=f"Model '{model_id}' could not be found. Select an available model and try again."
        )

    # Parse input JSON
    try:
        user_data = json.loads(input_data)
    except json.JSONDecodeError:
        api_error(
            status_code=400,
            code="INVALID_PREDICTION_INPUT",
            title="Invalid Prediction Input",
            message="The prediction input could not be read."
        )
    
    # Validate fields
    expected_fields = [field["name"] for field in metadata.get("features", [])]
    missing_fields = [field for field in expected_fields if field not in user_data]

    if missing_fields:
        api_error(
            status_code=400,
            code="MISSING_PREDICTION_FIELDS",
            title="Required Prediction Fields Missing",
            message="Provide a value for all required prediction fields and try again.",
            details={
                "missing_fields": missing_fields,
            },
        )

    # Collect expected fields
    model_input = {field: user_data[field] for field in expected_fields}

    # Load model
    try:
        model = storage.load_model_file(model_id)
    except FileNotFoundError:
        api_error(
            status_code=404,
            code="MODEL_FILE_NOT_FOUND",
            title="Model File Missing",
            message="The model record exists, but its model file could not be found. Retrain and save the model again."
        )
    except STORAGE_LIMIT_ERRORS as error:
        raise_storage_limit_api_error(error)
    except Exception as error:
        api_error(
            status_code=500,
            code='MODEL_LOAD_FAILED',
            title='Unable to load model',
            message=str(error)
        )

    # Prepare input according to model metadata
    try:
        dataframe = pd.DataFrame([model_input])
    except Exception as error:
        api_error(
            status_code=400,
            code="PREDICTION_INPUT_PREPARATION_FAILED",
            title="Invalid Prediction Input",
            message=str(error)
        )

    # Predict
    try:
        result = predict(model, dataframe)
    except Exception as error:
        api_error(
            status_code=500,
            code='MODEL_PREDICTION_FAILED',
            title='Prediction Failed',
            message=str(error)
        )

    # Response
    return {
        "success": True,
        "model_id": model_id,
        "model_name": metadata.get("model_name", model_id),
        "prediction": result["prediction"],
        "probabilities": result.get("probabilities", {}),
    }


# Serve frontend
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")