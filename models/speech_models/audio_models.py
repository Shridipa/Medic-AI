"""
Speech recognition and audio processing models for Phase 3.
Supports OpenAI Whisper and domain-specific speech models.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# ============================================================================
# SUPPORTED MODELS
# ============================================================================

SPEECH_MODELS = {
    "whisper-tiny": {
        "model_name": "openai/whisper-tiny",
        "source": "huggingface",
        "params": "39M",
        "speed": "Very Fast",
        "accuracy": "Good",
        "use_case": "Real-time, edge deployment"
    },
    "whisper-base": {
        "model_name": "openai/whisper-base",
        "source": "huggingface",
        "params": "74M",
        "speed": "Fast",
        "accuracy": "Very Good",
        "use_case": "Production, balanced"
    },
    "whisper-small": {
        "model_name": "openai/whisper-small",
        "source": "huggingface",
        "params": "244M",
        "speed": "Moderate",
        "accuracy": "Excellent",
        "use_case": "Medical transcription"
    },
    "whisper-medium": {
        "model_name": "openai/whisper-medium",
        "source": "huggingface",
        "params": "769M",
        "speed": "Slow",
        "accuracy": "SOTA",
        "use_case": "Research, highest accuracy"
    },
}


# ============================================================================
# AUDIO PREPROCESSING
# ============================================================================

class AudioPreprocessor:
    """Audio preprocessing utilities."""
    
    # Standard medical audio parameters
    SAMPLE_RATE = 16000
    N_MELS = 80
    N_FFT = 400
    HOP_LENGTH = 160
    CHUNK_LENGTH = 30  # 30 seconds per chunk
    
    @staticmethod
    def normalize_audio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        """Normalize audio to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio
    
    @staticmethod
    def remove_silence(
        audio: np.ndarray,
        sr: int = SAMPLE_RATE,
        threshold_db: float = -40,
    ) -> np.ndarray:
        """Remove silence from audio using energy-based VAD."""
        import librosa
        
        # Compute energy
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        db = librosa.power_to_db(np.abs(S), ref=np.max)
        
        # Find non-silent frames
        energy = np.mean(db, axis=0)
        non_silent_frames = energy > threshold_db
        
        # Convert to samples
        hop_length = len(audio) // len(energy)
        non_silent_samples = np.repeat(non_silent_frames, hop_length)
        
        # Trim
        audio = audio[non_silent_samples[:len(audio)]]
        return audio
    
    @staticmethod
    def augment_audio(
        audio: np.ndarray,
        sr: int = SAMPLE_RATE,
        noise_factor: float = 0.005,
        speed_range: Tuple[float, float] = (0.9, 1.1),
    ) -> List[np.ndarray]:
        """Generate audio augmentations for robustness."""
        import librosa
        
        augmented = [audio]  # Original
        
        # Add Gaussian noise
        noisy = audio + noise_factor * np.random.randn(len(audio))
        augmented.append(np.clip(noisy, -1, 1))
        
        # Speed perturbation
        speed = np.random.uniform(*speed_range)
        fast = librosa.effects.time_stretch(audio, rate=speed)
        augmented.append(fast)
        
        return augmented


# ============================================================================
# SPEECH-TO-TEXT MODELS
# ============================================================================

class SpeechToTextModel:
    """Wrapper for speech-to-text models (Whisper)."""
    
    def __init__(
        self,
        model_name: str = "whisper-base",
        device: str = "cuda",
        language: str = "en",
    ):
        """
        Initialize speech-to-text model.
        
        Args:
            model_name: Model to use (whisper-tiny, whisper-base, etc.)
            device: Device to run on (cuda or cpu)
            language: Language code (en, es, fr, etc.)
        """
        self.model_name = model_name
        self.device = device
        self.language = language
        
        if model_name not in SPEECH_MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.config = SPEECH_MODELS[model_name]
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model from transformers."""
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
            
            model_id = "openai/whisper-base"  # Use openai models
            if "tiny" in self.model_name:
                model_id = "openai/whisper-tiny"
            elif "small" in self.model_name:
                model_id = "openai/whisper-small"
            elif "medium" in self.model_name:
                model_id = "openai/whisper-medium"
            
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if "cuda" in str(self.device) else torch.float32,
                low_cpu_mem_usage=True,
            ).to(self.device)
            
            self.model.eval()
            
            logger.info(f"✓ Loaded {self.model_name} on {self.device}")
        
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def transcribe(
        self,
        audio: np.ndarray,
        sr: int = AudioPreprocessor.SAMPLE_RATE,
    ) -> Dict:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio waveform (numpy array)
            sr: Sample rate
        
        Returns:
            Dict with text, confidence, duration
        """
        try:
            # Preprocess
            audio = AudioPreprocessor.normalize_audio(audio, sr)
            
            # Prepare input
            inputs = self.processor(
                audio,
                sampling_rate=sr,
                return_tensors="pt"
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Transcribe
            with torch.no_grad():
                generated_ids = self.model.generate(
                    inputs["input_features"],
                    language=self.language,
                    max_new_tokens=256,
                )
            
            # Decode
            transcription = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            duration = len(audio) / sr
            
            return {
                "text": transcription,
                "duration": duration,
                "model": self.model_name,
                "language": self.language,
            }
        
        except Exception as e:
            logger.error(f"Transcription error: {str(e)}")
            return {
                "text": "",
                "error": str(e),
                "duration": 0,
            }
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            "name": self.model_name,
            "parameters": self.config["params"],
            "speed": self.config["speed"],
            "accuracy": self.config["accuracy"],
            "use_case": self.config["use_case"],
            "device": str(self.device),
        }


# ============================================================================
# CLINICAL SPEECH CLASSIFIER
# ============================================================================

class ClinicalSpeechClassifier(torch.nn.Module):
    """
    Classify clinical speech into symptom categories.
    Uses Whisper embeddings + fine-tuning head.
    """
    
    def __init__(
        self,
        num_symptoms: int = 46,
        dropout: float = 0.3,
        device: str = "cuda",
    ):
        """
        Initialize clinical speech classifier.
        
        Args:
            num_symptoms: Number of symptom classes
            dropout: Dropout rate
            device: Device to run on
        """
        super().__init__()
        
        self.num_symptoms = num_symptoms
        self.device = device
        self.embedding_dim = 768  # Whisper embedding dimension
        
        # Classification head
        self.dropout = torch.nn.Dropout(dropout)
        self.dense = torch.nn.Linear(self.embedding_dim, 256)
        self.activation = torch.nn.ReLU()
        self.classification_head = torch.nn.Linear(256, num_symptoms)
        
        # Ensure on correct device
        self.to(device)
    
    def forward(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for classification.
        
        Args:
            embeddings: Whisper embeddings (batch_size, embedding_dim)
        
        Returns:
            Logits for each symptom (batch_size, num_symptoms)
        """
        # Dense layers
        x = self.dropout(embeddings)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Classification
        logits = self.classification_head(x)
        
        return logits
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model": "ClinicalSpeechClassifier",
            "total_parameters": f"{total_params:,}",
            "trainable_parameters": f"{trainable_params:,}",
            "num_symptoms": self.num_symptoms,
            "embedding_dim": self.embedding_dim,
            "device": str(self.device),
        }


# ============================================================================
# FACTORY
# ============================================================================

class SpeechModelFactory:
    """Factory for creating speech models."""
    
    @staticmethod
    def create_speech_to_text(
        model_name: str = "whisper-base",
        device: str = "cuda",
        language: str = "en",
    ) -> SpeechToTextModel:
        """Create speech-to-text model."""
        return SpeechToTextModel(
            model_name=model_name,
            device=device,
            language=language,
        )
    
    @staticmethod
    def create_speech_classifier(
        num_symptoms: int = 46,
        dropout: float = 0.3,
        device: str = "cuda",
    ) -> ClinicalSpeechClassifier:
        """Create clinical speech classifier."""
        return ClinicalSpeechClassifier(
            num_symptoms=num_symptoms,
            dropout=dropout,
            device=device,
        )
    
    @staticmethod
    def get_available_models() -> List[str]:
        """Get list of available models."""
        return list(SPEECH_MODELS.keys())
