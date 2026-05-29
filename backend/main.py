"""
FastAPI backend for Medic AI medical assistant.
Provides REST API for image analysis, predictions, and explainability.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import torch
import numpy as np
import cv2
from PIL import Image
import io
import base64
import logging
from pathlib import Path

# Add project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.utils import setup_logger, get_config, get_device
from models.architectures.image_models import ModelFactory
from training.trainer import InferenceEngine
from datasets.data_loader import MedicalImageTransforms
from explainability.grad_cam import GradCAM
from backend.nlp_endpoints import router as nlp_router
from backend.speech_endpoints import router as speech_router
from backend.multimodal_endpoints import router as multimodal_router

logger = setup_logger(__name__)

# ============================================================================
# FASTAPI APP SETUP
# ============================================================================

app = FastAPI(
    title="Medic AI Medical Assistant",
    description="Multimodal medical AI system for disease prediction and explainable diagnostics",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# GLOBAL STATE
# ============================================================================

class AppState:
    """Application state management."""
    
    def __init__(self):
        self.config = get_config()
        self.device = get_device()
        self.model = None
        self.inference_engine = None
        self.grad_cam = None
        self.class_names = self.config.get("datasets.phase1.classes")
    
    def load_model(self, model_name: str = "resnet50"):
        """Load a trained model."""
        logger.info(f"Loading model: {model_name}")
        
        self.model = ModelFactory.create_model(
            model_name=model_name,
            num_classes=len(self.class_names),
            pretrained=False,
            device=self.device,
        )
        
        # Load checkpoint (if available)
        model_dir = Path(self.config.get("directories.models"))
        checkpoints = list(model_dir.glob(f"{model_name}*.pt"))
        
        if checkpoints:
            latest_checkpoint = sorted(checkpoints)[-1]
            logger.info(f"Loading checkpoint: {latest_checkpoint}")
            checkpoint = torch.load(latest_checkpoint, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state"])
        
        self.inference_engine = InferenceEngine(
            model=self.model,
            device=self.device,
            class_names=self.class_names,
        )
        
        logger.info("Model loaded successfully")

# Initialize app state
app_state = AppState()

# ============================================================================
# PYDANTIC MODELS (Request/Response)
# ============================================================================

class PredictionResponse(BaseModel):
    """Prediction response."""
    predicted_class: str
    confidence: float
    all_predictions: List[dict]  # [{class: str, confidence: float}, ...]
    model_name: str
    image_size: tuple

class ExplanationResponse(BaseModel):
    """Explanation response with Grad-CAM."""
    predicted_class: str
    confidence: float
    explanation: str
    heatmap_image: str  # Base64 encoded
    overlay_image: str  # Base64 encoded

# ============================================================================
# HEALTH CHECK ENDPOINT
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": app_state.model is not None,
        "device": str(app_state.device),
    }

# ============================================================================
# PREDICTION ENDPOINTS
# ============================================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """
    Predict disease from chest X-ray image.
    
    Args:
        file: X-ray image file
    
    Returns:
        Prediction with confidence scores
    """
    
    if app_state.model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Preprocess
        transform = MedicalImageTransforms.get_val_transforms()
        image_tensor = transform(image).unsqueeze(0).to(app_state.device)
        
        # Predict
        predictions, confidences = app_state.inference_engine.predict(image_tensor)
        
        # Convert to Python native types
        predicted_class = str(predictions[0])
        confidence = float(confidences[0])
        
        # Return all_predictions
        all_preds = [
            {"class": predicted_class, "confidence": confidence}
        ]
        
        return PredictionResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            all_predictions=all_preds,
            model_name="ResNet50",
            image_size=(224, 224),
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-with-explanation")
async def predict_with_explanation(file: UploadFile = File(...)) -> ExplanationResponse:
    """
    Predict and generate Grad-CAM explanation.
    
    Args:
        file: X-ray image file
    
    Returns:
        Prediction with heatmap and overlay
    """
    
    if app_state.model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_np = np.array(image) / 255.0  # Normalize to [0, 1]
        
        # Preprocess
        transform = MedicalImageTransforms.get_val_transforms()
        image_tensor = transform(image).unsqueeze(0).to(app_state.device)
        
        # Predict
        predictions, confidences = app_state.inference_engine.predict(image_tensor)
        predicted_class = str(predictions[0])
        confidence = float(confidences[0])
        
        # Generate Grad-CAM
        if app_state.grad_cam is None:
            app_state.grad_cam = GradCAM(
                model=app_state.model,
                target_layer="backbone.layer4",  # Adjust based on model
                device=app_state.device,
            )
        
        cam = app_state.grad_cam.generate_cam(image_tensor)
        heatmap = np.uint8(255 * cam)
        overlay = GradCAM.overlay_cam_on_image(image_np, cam)
        
        # Encode images to base64
        _, heatmap_buffer = cv2.imencode(".png", heatmap)
        heatmap_b64 = base64.b64encode(heatmap_buffer).decode()
        
        _, overlay_buffer = cv2.imencode(".png", (overlay * 255).astype(np.uint8))
        overlay_b64 = base64.b64encode(overlay_buffer).decode()
        
        # Generate explanation
        explanation = f"The model predicts {predicted_class} with {confidence:.1%} confidence. " \
                     f"The Grad-CAM heatmap highlights regions contributing to this prediction."
        
        return ExplanationResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            explanation=explanation,
            heatmap_image=f"data:image/png;base64,{heatmap_b64}",
            overlay_image=f"data:image/png;base64,{overlay_b64}",
        )
    
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# MODEL MANAGEMENT ENDPOINTS
# ============================================================================

@app.post("/load-model/{model_name}")
async def load_model(model_name: str):
    """Load a specific model."""
    try:
        app_state.load_model(model_name)
        return {"status": "success", "model": model_name}
    except Exception as e:
        logger.error(f"Model loading error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def get_available_models():
    """Get list of available models."""
    return {"models": ModelFactory.get_available_models()}

# Include NLP endpoints
app.include_router(nlp_router)

# Include Speech endpoints
app.include_router(speech_router)

# Include Multimodal endpoints
app.include_router(multimodal_router)

if __name__ == "__main__":
    import uvicorn
    
    # Load model on startup
    app_state.load_model("resnet50")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
