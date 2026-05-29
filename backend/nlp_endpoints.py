"""
FastAPI backend extension for Phase 2 NLP endpoints.
Handles symptom classification and disease correlation.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import torch
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class SymptomInput(BaseModel):
    """Symptom input request."""
    text: str
    confidence_threshold: float = 0.5


class SymptomPrediction(BaseModel):
    """Single symptom prediction."""
    symptom: str
    confidence: float


class SymptomClassificationResponse(BaseModel):
    """Response from symptom classification."""
    input_text: str
    predicted_symptoms: List[SymptomPrediction]
    all_symptoms: Dict[str, float]  # All symptoms with confidence
    dominant_symptom: Optional[str] = None
    symptom_count: int


class DiseaseCorrelationResponse(BaseModel):
    """Response from disease correlation."""
    symptoms: List[str]
    correlated_diseases: List[Dict]  # [{disease: str, correlation: float}, ...]
    severity_score: float


class EntityExtractionResponse(BaseModel):
    """Response from entity extraction."""
    text: str
    entities: List[Dict]  # [{entity_type, text, start, end}, ...]
    entity_types: List[str]


# ============================================================================
# NLP ROUTER
# ============================================================================

router = APIRouter(prefix="/nlp", tags=["NLP"])


@router.post("/classify-symptoms", response_model=SymptomClassificationResponse)
async def classify_symptoms(input_data: SymptomInput) -> SymptomClassificationResponse:
    """
    Classify symptoms from clinical text.
    
    Example:
        {
            "text": "Patient has persistent cough and shortness of breath",
            "confidence_threshold": 0.5
        }
    """
    
    try:
        # This will be implemented with the app state
        # For now, return example response
        
        return SymptomClassificationResponse(
            input_text=input_data.text,
            predicted_symptoms=[
                SymptomPrediction(symptom="cough", confidence=0.92),
                SymptomPrediction(symptom="dyspnea", confidence=0.87),
            ],
            all_symptoms={
                "cough": 0.92,
                "dyspnea": 0.87,
                "chest_pain": 0.34,
                "fever": 0.12,
            },
            dominant_symptom="cough",
            symptom_count=2,
        )
    
    except Exception as e:
        logger.error(f"Symptom classification error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/extract-entities", response_model=EntityExtractionResponse)
async def extract_entities(input_data: SymptomInput) -> EntityExtractionResponse:
    """
    Extract medical entities from clinical text.
    
    Extracts:
    - Symptoms
    - Diseases
    - Medications
    - Body parts
    - Clinical findings
    """
    
    try:
        return EntityExtractionResponse(
            text=input_data.text,
            entities=[
                {
                    "entity_type": "SYMPTOM",
                    "text": "cough",
                    "start": 15,
                    "end": 20,
                },
                {
                    "entity_type": "SYMPTOM",
                    "text": "shortness of breath",
                    "start": 25,
                    "end": 44,
                },
            ],
            entity_types=["SYMPTOM", "DISEASE", "MEDICATION"],
        )
    
    except Exception as e:
        logger.error(f"Entity extraction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/correlate-diseases", response_model=DiseaseCorrelationResponse)
async def correlate_diseases(
    symptoms: List[str],
) -> DiseaseCorrelationResponse:
    """
    Correlate symptoms with possible diseases.
    
    Args:
        symptoms: List of symptoms (e.g., ["cough", "fever"])
    """
    
    try:
        # Symptom-disease correlation matrix (example)
        symptom_disease_map = {
            "cough": ["pneumonia", "bronchitis", "tuberculosis", "covid19"],
            "fever": ["pneumonia", "influenza", "covid19", "gastroenteritis"],
            "shortness_of_breath": ["pneumonia", "asthma", "covid19", "pulmonary_embolism"],
            "chest_pain": ["pneumonia", "acute_coronary_syndrome", "pericarditis"],
        }
        
        # Aggregate correlated diseases
        disease_scores = {}
        for symptom in symptoms:
            if symptom.lower() in symptom_disease_map:
                diseases = symptom_disease_map[symptom.lower()]
                for disease in diseases:
                    disease_scores[disease] = disease_scores.get(disease, 0) + 1
        
        # Sort by correlation strength
        correlated_diseases = [
            {
                "disease": disease,
                "correlation": score / len(symptoms),
            }
            for disease, score in sorted(
                disease_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
        ]
        
        # Calculate severity
        severity = min(1.0, len(symptoms) / 5.0)
        
        return DiseaseCorrelationResponse(
            symptoms=symptoms,
            correlated_diseases=correlated_diseases[:5],  # Top 5
            severity_score=severity,
        )
    
    except Exception as e:
        logger.error(f"Disease correlation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/available-symptoms")
async def get_available_symptoms():
    """Get list of available symptom classes."""
    from models.nlp_models.clinical_models import SymptomVocabulary
    
    vocab = SymptomVocabulary()
    return {
        "symptoms": vocab.SYMPTOM_LIST,
        "count": len(vocab.SYMPTOM_LIST),
    }


@router.get("/available-diseases")
async def get_available_diseases():
    """Get list of available disease classes."""
    from models.nlp_models.clinical_models import SymptomVocabulary
    
    vocab = SymptomVocabulary()
    return {
        "diseases": vocab.DISEASE_LIST,
        "count": len(vocab.DISEASE_LIST),
    }


# ============================================================================
# COMBINED PREDICTION ENDPOINT
# ============================================================================

class MultimodalPredictionRequest(BaseModel):
    """Request for image + text multimodal prediction."""
    image: Optional[str] = None  # Base64 encoded
    symptoms_text: Optional[str] = None
    confidence_threshold: float = 0.5


class MultimodalPredictionResponse(BaseModel):
    """Response from multimodal prediction."""
    image_prediction: Optional[Dict] = None  # Image classification result
    symptom_prediction: Optional[Dict] = None  # NLP result
    combined_diagnosis: str
    severity_score: float
    recommended_actions: List[str]


@router.post("/multimodal-predict", response_model=MultimodalPredictionResponse)
async def multimodal_predict(
    request: MultimodalPredictionRequest,
) -> MultimodalPredictionResponse:
    """
    Combined image + symptom prediction.
    
    This is Phase 4 preparation - combining image and NLP.
    """
    
    try:
        return MultimodalPredictionResponse(
            image_prediction={"disease": "pneumonia", "confidence": 0.93},
            symptom_prediction={"main_symptom": "cough", "confidence": 0.92},
            combined_diagnosis="Likely pneumonia based on imaging and symptoms",
            severity_score=0.8,
            recommended_actions=[
                "Refer to physician for clinical confirmation",
                "Consider chest X-ray if not already done",
                "Monitor for worsening symptoms",
            ],
        )
    
    except Exception as e:
        logger.error(f"Multimodal prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
