import asyncio
import base64
import contextlib
import io
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from PIL import Image

from src.api.schemas import ExplainedPredictionResponse, PredictionResponse
from src.explain import generate_explanations
from src.inference import InferencePipeline

router = APIRouter()

# Maximum file size allowed for upload: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024

def get_pipeline(request: Request) -> InferencePipeline:
    """
    Dependency to retrieve the preloaded InferencePipeline from app.state

    Args:
        request (Request): The FastAPI request object.

    Returns:
        InferencePipeline: The inference pipeline
            instance stored in the application state.
    """
    return request.app.state.pipeline


def encode_array_to_png(arr: np.ndarray) -> str:
    """
    Encodes a NumPy array as a PNG image in a base64 string.

    Args:
        arr (np.ndarray): The image array (float [0, 1] or uint8 [0, 255]).

    Returns:
        str: Base64-encoded PNG image string.
    """
    # If array is float [0.0, 1.0], convert to uint8 [0, 255]
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)

    img = Image.fromarray(arr)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@router.get("/")
def root() -> dict:
    return {"message": "Welcome to the Diabetic Retinopathy API. Use /docs to see interactive documentation."}


@router.get("/health")
def health_check(request: Request) -> dict:
    """
    Checks the health status of the API and if the model pipeline is loaded.

    Args:
        request (Request): The FastAPI request object.

    Returns:
        dict: A dictionary with API health status and model loading state.

    Raises:
        HTTPException: If the model pipeline is not loaded.
    """
    # Check whether pipeline is initialized in the app
    if not hasattr(request.app.state, "pipeline") or request.app.state.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model pipeline is not loaded yet."
        )

    return {
        "status": "healthy",
        "model_loaded": True
    }


@contextlib.asynccontextmanager
async def validate_and_save_upload(file: UploadFile) -> AsyncIterator[Path]:
    """
    Validates the uploaded file, checks if it is a valid image,
    and saves it temporarily for processing.

    Args:
        file (UploadFile): The uploaded image file.

    Yields:
        Path: The path to the temporarily saved image file.

    Raises:
        HTTPException: If the file is too large or not a valid image.
    """
    # Read up to MAX_FILE_SIZE + 1 bytes and check size
    contents = await file.read(MAX_FILE_SIZE + 1)
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum allowed size is 10 MB."
        )

    # Verify given file is an image
    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. The file is corrupted or not a supported image format."
        ) from e

    # Temporary file to pass its path to inference method
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        temp_file.write(contents)
        temp_path = Path(temp_file.name)

    try:
        # Yield temporary file path
        yield temp_path
    finally:
        # Delete temporary file
        if temp_path.exists():
            temp_path.unlink()


@router.post("/predict", response_model=PredictionResponse)
async def predict_image(request: Request,
                        file: UploadFile = File(...),
                        pipeline: InferencePipeline = Depends(get_pipeline)) -> dict:
    """
    Returns a prediction for diabetic retinopathy.

    Args:
        file (UploadFile): The uploaded image file.

    Returns:
        dict: A dictionary containing:
            - "filename" (str): The name of the uploaded file.
            - "prediction" (dict): The prediction for the uploaded file.
    """
    async with (
        validate_and_save_upload(file) as temp_path,
        request.app.state.model_lock,
    ):
            # Separate thread to avoid blocking main event loop
            prediction_result = await asyncio.to_thread(
                pipeline.predict_single, temp_path
            )

    return {
        "filename": file.filename,
        "prediction": prediction_result,
    }


@router.post("/explain", response_model=ExplainedPredictionResponse)
async def explain(request: Request,
                  file: UploadFile = File(...),
                  pipeline: InferencePipeline = Depends(get_pipeline)) -> dict:
    """
    Returns a prediction and visual explanations for diabetic retinopathy.

    Args:
        file (UploadFile): The uploaded image file.

    Returns:
        dict: A dictionary containing:
            - "filename" (str): The name of the uploaded file.
            - "prediction" (dict): The prediction for the uploaded file.
            - "preprocessed" (str): Base64-encoded PNG of the preprocessed input image.
            - "classifier_cam" (str): Base64-encoded PNG of the Grad-CAM map for the classifier model (predicted class).
            - "regressor_cam" (str): Base64-encoded PNG of the Grad-CAM map for the regressor model (severity score).
    """
    async with (
        validate_and_save_upload(file) as temp_path,
        request.app.state.model_lock,
    ):
            # Separate thread to avoid blocking main event loop
            explanations = await asyncio.to_thread(
                generate_explanations, temp_path, pipeline
            )

    return {
        "filename": file.filename,
        "prediction": explanations["prediction"],
        "preprocessed": encode_array_to_png(explanations["preprocessed"]),
        "classifier_cam": encode_array_to_png(explanations["cam_clf"]),
        "regressor_cam": encode_array_to_png(explanations["cam_reg"])
    }