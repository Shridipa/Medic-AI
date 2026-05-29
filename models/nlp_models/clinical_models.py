"""
Clinical NLP models for symptom understanding and medical entity extraction.
Includes BioBERT, ClinicalBERT, and DistilBERT implementations.
"""

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
)
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# AVAILABLE CLINICAL MODELS
# ============================================================================

CLINICAL_MODELS = {
    "biobert": {
        "model_name": "dmis-lab/biobert-base-cased-v1.1",
        "description": "BioBERT: BERT for biomedical text",
        "domain": "general_biomedical",
    },
    "clinicalbert": {
        "model_name": "medicalai/ClinicalBERT",
        "description": "ClinicalBERT: BERT for clinical notes",
        "domain": "clinical_notes",
    },
    "distilbert": {
        "model_name": "distilbert-base-uncased",
        "description": "DistilBERT: Lightweight BERT",
        "domain": "general",
    },
    "pubmedbert": {
        "model_name": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        "description": "PubMedBERT: BERT trained on PubMed abstracts",
        "domain": "biomedical_research",
    },
}


# ============================================================================
# SYMPTOM CLASSIFICATION MODEL
# ============================================================================

class SymptomClassifier(nn.Module):
    """BioBERT-based symptom classification model."""
    
    def __init__(
        self,
        model_name: str = "biobert",
        num_symptoms: int = 50,
        dropout: float = 0.3,
    ):
        """
        Initialize symptom classifier.
        
        Args:
            model_name: Pre-trained model name ("biobert", "clinicalbert", etc.)
            num_symptoms: Number of symptom classes
            dropout: Dropout rate
        """
        super().__init__()
        
        # Get model config
        if model_name not in CLINICAL_MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(CLINICAL_MODELS.keys())}")
        
        model_config = CLINICAL_MODELS[model_name]
        self.model_name = model_name
        self.tokenizer_name = model_config["model_name"]
        
        # Load pre-trained model
        self.bert = AutoModel.from_pretrained(model_config["model_name"])
        hidden_size = self.bert.config.hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_symptoms),
        )
        
        logger.info(f"Initialized {model_name} symptom classifier")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs (batch_size, seq_len)
            attention_mask: Attention mask (batch_size, seq_len)
        
        Returns:
            logits: Symptom logits (batch_size, num_symptoms)
            embeddings: BERT embeddings (batch_size, hidden_size)
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        # Use [CLS] token embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        
        # Classification
        logits = self.classifier(self.dropout(cls_embedding))
        
        return logits, cls_embedding


# ============================================================================
# MEDICAL ENTITY EXTRACTION MODEL (NER)
# ============================================================================

class MedicalEntityExtractor(nn.Module):
    """BioBERT-based medical entity extraction (NER)."""
    
    def __init__(
        self,
        model_name: str = "biobert",
        num_labels: int = 9,  # B-SYMPTOM, I-SYMPTOM, B-DISEASE, I-DISEASE, etc.
    ):
        """
        Initialize entity extractor.
        
        Args:
            model_name: Pre-trained model name
            num_labels: Number of NER tags
        """
        super().__init__()
        
        if model_name not in CLINICAL_MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model_config = CLINICAL_MODELS[model_name]
        self.model_name = model_name
        
        # Load pre-trained model for token classification
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_config["model_name"],
            num_labels=num_labels,
        )
        
        logger.info(f"Initialized {model_name} entity extractor with {num_labels} labels")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for token classification.
        
        Returns:
            logits: Token classification logits (batch_size, seq_len, num_labels)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        return outputs.logits


# ============================================================================
# DISEASE CORRELATION MODEL
# ============================================================================

class DiseaseCorrelationModel(nn.Module):
    """Correlates symptoms with diseases."""
    
    def __init__(
        self,
        num_symptoms: int = 50,
        num_diseases: int = 20,
        embedding_dim: int = 256,
    ):
        """
        Initialize disease correlation model.
        
        Args:
            num_symptoms: Number of symptom types
            num_diseases: Number of disease types
            embedding_dim: Embedding dimension
        """
        super().__init__()
        
        # Symptom and disease embeddings
        self.symptom_embedding = nn.Embedding(num_symptoms, embedding_dim)
        self.disease_embedding = nn.Embedding(num_diseases, embedding_dim)
        
        # Attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=8,
            dropout=0.2,
        )
        
        # Correlation head
        self.correlation_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_diseases),
        )
        
        logger.info(f"Initialized disease correlation model")
    
    def forward(
        self,
        symptom_ids: torch.Tensor,  # (batch_size, num_symptoms)
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict disease correlations from symptoms.
        
        Returns:
            disease_logits: Disease predictions (batch_size, num_diseases)
            correlations: Symptom-disease correlations
        """
        # Get symptom embeddings
        symptom_embeds = self.symptom_embedding(symptom_ids)  # (B, num_symptoms, dim)
        
        # Apply attention
        attended, weights = self.attention(
            symptom_embeds,
            symptom_embeds,
            symptom_embeds,
            need_weights=True,
        )
        
        # Aggregate symptom information
        aggregated = torch.mean(attended, dim=1)  # (B, dim)
        max_pooled = torch.max(attended, dim=1)[0]  # (B, dim)
        
        # Combine representations
        combined = torch.cat([aggregated, max_pooled], dim=1)  # (B, 2*dim)
        
        # Predict diseases
        disease_logits = self.correlation_head(combined)
        
        return disease_logits, weights


# ============================================================================
# MODEL FACTORY
# ============================================================================

class CLINICALModelFactory:
    """Factory for creating clinical NLP models."""
    
    @staticmethod
    def create_symptom_classifier(
        model_name: str = "biobert",
        num_symptoms: int = 50,
        device: Optional[torch.device] = None,
    ) -> SymptomClassifier:
        """Create symptom classification model."""
        model = SymptomClassifier(model_name=model_name, num_symptoms=num_symptoms)
        
        if device:
            model = model.to(device)
        
        return model
    
    @staticmethod
    def create_entity_extractor(
        model_name: str = "biobert",
        num_labels: int = 9,
        device: Optional[torch.device] = None,
    ) -> MedicalEntityExtractor:
        """Create entity extraction model."""
        model = MedicalEntityExtractor(model_name=model_name, num_labels=num_labels)
        
        if device:
            model = model.to(device)
        
        return model
    
    @staticmethod
    def create_disease_correlation(
        num_symptoms: int = 50,
        num_diseases: int = 20,
        device: Optional[torch.device] = None,
    ) -> DiseaseCorrelationModel:
        """Create disease correlation model."""
        model = DiseaseCorrelationModel(
            num_symptoms=num_symptoms,
            num_diseases=num_diseases,
        )
        
        if device:
            model = model.to(device)
        
        return model
    
    @staticmethod
    def get_available_models() -> List[str]:
        """Get list of available clinical models."""
        return list(CLINICAL_MODELS.keys())
    
    @staticmethod
    def get_tokenizer(model_name: str = "biobert"):
        """Get tokenizer for clinical model."""
        if model_name not in CLINICAL_MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model_config = CLINICAL_MODELS[model_name]
        return AutoTokenizer.from_pretrained(model_config["model_name"])


# ============================================================================
# UTILITIES
# ============================================================================

class SymptomVocabulary:
    """Symptom vocabulary and mappings."""
    
    # Comprehensive symptom list for medical diagnosis
    SYMPTOM_LIST = [
        # Respiratory
        "cough", "shortness_of_breath", "chest_pain", "wheezing",
        "sputum_production", "stridor", "dyspnea", "respiratory_distress",
        
        # Constitutional
        "fever", "chills", "fatigue", "malaise", "weight_loss",
        "night_sweats", "weakness", "general_malaise",
        
        # GI
        "nausea", "vomiting", "diarrhea", "abdominal_pain", "constipation",
        "loss_of_appetite", "bloating", "heartburn",
        
        # Neuro
        "headache", "dizziness", "syncope", "confusion", "altered_consciousness",
        "tremor", "seizure", "numbness",
        
        # Cardiovascular
        "palpitations", "arrhythmia", "tachycardia", "bradycardia",
        "hypertension", "hypotension", "edema", "cyanosis",
        
        # Other
        "rash", "skin_lesions", "joint_pain", "muscle_pain", "sore_throat",
    ]
    
    # Disease list for correlation
    DISEASE_LIST = [
        "pneumonia", "tuberculosis", "covid19", "influenza",
        "bronchitis", "asthma", "copd", "pneumonitis",
        "congestive_heart_failure", "myocarditis", "pericarditis",
        "gastroenteritis", "appendicitis", "pancreatitis",
        "meningitis", "encephalitis", "sepsis",
        "pulmonary_embolism", "acute_coronary_syndrome",
        "acute_respiratory_distress_syndrome", "viral_infection",
    ]
    
    def __init__(self):
        self.symptom_to_idx = {s: i for i, s in enumerate(self.SYMPTOM_LIST)}
        self.idx_to_symptom = {i: s for s, i in self.symptom_to_idx.items()}
        
        self.disease_to_idx = {d: i for i, d in enumerate(self.DISEASE_LIST)}
        self.idx_to_disease = {i: d for d, i in self.disease_to_idx.items()}
    
    def get_symptom_idx(self, symptom: str) -> Optional[int]:
        """Get index for symptom."""
        return self.symptom_to_idx.get(symptom.lower())
    
    def get_disease_idx(self, disease: str) -> Optional[int]:
        """Get index for disease."""
        return self.disease_to_idx.get(disease.lower())
    
    @property
    def num_symptoms(self) -> int:
        return len(self.SYMPTOM_LIST)
    
    @property
    def num_diseases(self) -> int:
        return len(self.DISEASE_LIST)
