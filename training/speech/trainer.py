"""
Training framework for Phase 3 speech models.
Supports Whisper-based speech-to-text and clinical speech classification.
"""

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ============================================================================
# SPEECH CLASSIFICATION TRAINER
# ============================================================================

class SpeechClassificationTrainer:
    """Trainer for clinical speech classification."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cuda",
        checkpoint_dir: str = "models/checkpoints",
    ):
        """
        Initialize trainer.
        
        Args:
            model: Clinical speech classifier model
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_f1 = 0
        self.training_history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_f1": [],
        }
    
    def train(
        self,
        train_dataloader,
        val_dataloader: Optional = None,
        num_epochs: int = 20,
        learning_rate: float = 2e-5,
        early_stopping_patience: int = 5,
        model_name: str = "speech_classifier",
    ):
        """
        Train speech classification model.
        
        Args:
            train_dataloader: Training data
            val_dataloader: Validation data
            num_epochs: Number of training epochs
            learning_rate: Learning rate
            early_stopping_patience: Early stopping patience
            model_name: Model name for checkpoints
        """
        
        # Setup optimizer
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        # Loss function for multi-label classification
        loss_fn = torch.nn.BCEWithLogitsLoss()
        
        patience_counter = 0
        
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Optimizer: AdamW (lr={learning_rate})")
        logger.info(f"Loss: BCEWithLogitsLoss (multi-label)")
        
        for epoch in range(num_epochs):
            # Train step
            train_loss = self._train_epoch(train_dataloader, optimizer, loss_fn)
            
            # Validation step
            if val_dataloader is not None:
                val_loss, val_f1 = self._validate_epoch(val_dataloader, loss_fn)
            else:
                val_loss = train_loss
                val_f1 = 0
            
            # Learning rate schedule
            scheduler.step()
            
            # Logging
            logger.info(
                f"[Epoch {epoch+1}/{num_epochs}] "
                f"Train Loss: {train_loss:.4f}, "
                f"Val Loss: {val_loss:.4f}, "
                f"Val F1: {val_f1:.4f}"
            )
            
            # Save history
            self.training_history["epoch"].append(epoch + 1)
            self.training_history["train_loss"].append(float(train_loss))
            self.training_history["val_loss"].append(float(val_loss))
            self.training_history["val_f1"].append(float(val_f1))
            
            # Save best model
            if val_f1 > self.best_f1:
                self.best_f1 = val_f1
                patience_counter = 0
                self._save_checkpoint(model_name, epoch)
                logger.info(f"  ✓ New best F1: {val_f1:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
    
    def _train_epoch(self, dataloader, optimizer, loss_fn) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(dataloader, desc="Training", leave=False):
            # Move to device
            embeddings = batch["embeddings"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass
            logits = self.model(embeddings)
            loss = loss_fn(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def _validate_epoch(self, dataloader, loss_fn) -> Tuple[float, float]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                embeddings = batch["embeddings"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                logits = self.model(embeddings)
                loss = loss_fn(logits, labels)
                
                total_loss += loss.item()
                
                # Predictions (threshold 0.5)
                preds = (torch.sigmoid(logits) > 0.5).float()
                
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                num_batches += 1
        
        # Compute F1
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        # Micro-averaged F1
        tp = (all_preds * all_labels).sum().item()
        fp = (all_preds * (1 - all_labels)).sum().item()
        fn = ((1 - all_preds) * all_labels).sum().item()
        
        f1 = tp / (tp + 0.5 * (fp + fn) + 1e-8)
        
        return total_loss / num_batches, f1
    
    def _save_checkpoint(self, model_name: str, epoch: int):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"{model_name}_epoch{epoch+1}.pt"
        
        torch.save({
            "epoch": epoch + 1,
            "model_state": self.model.state_dict(),
            "best_f1": self.best_f1,
        }, checkpoint_path)
        
        logger.debug(f"Saved checkpoint to {checkpoint_path}")
    
    def save_history(self, model_name: str):
        """Save training history to JSON."""
        history_path = self.checkpoint_dir / f"{model_name}_history.json"
        
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        logger.info(f"Saved history to {history_path}")


# ============================================================================
# SPEECH INFERENCE ENGINE
# ============================================================================

class SpeechInferenceEngine:
    """Engine for speech model inference."""
    
    def __init__(
        self,
        speech_to_text_model,  # SpeechToTextModel
        classification_model: Optional[torch.nn.Module] = None,
        device: str = "cuda",
    ):
        """
        Initialize inference engine.
        
        Args:
            speech_to_text_model: Whisper-based model
            classification_model: Optional clinical classifier
            device: Device to run on
        """
        self.s2t_model = speech_to_text_model
        self.classifier = classification_model
        self.device = device
    
    def process_audio(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        symptom_threshold: float = 0.5,
    ) -> Dict:
        """
        Process audio: transcribe and classify symptoms.
        
        Args:
            audio: Audio waveform
            sr: Sample rate
            symptom_threshold: Threshold for symptom classification
        
        Returns:
            Dict with transcription, symptoms, confidence
        """
        
        # Transcribe
        transcription_result = self.s2t_model.transcribe(audio, sr)
        
        result = {
            "transcription": transcription_result.get("text", ""),
            "duration": transcription_result.get("duration", 0),
            "language": transcription_result.get("language", "en"),
        }
        
        # Classify symptoms if classifier available
        if self.classifier is not None:
            try:
                # Get embeddings from text
                embeddings = self._get_text_embeddings(
                    transcription_result["text"]
                )
                
                # Classify
                with torch.no_grad():
                    logits = self.classifier(embeddings)
                    probs = torch.sigmoid(logits)
                
                # Get symptom predictions
                symptom_indices = torch.where(
                    probs > symptom_threshold
                )[1].cpu().numpy()
                
                result["predicted_symptoms"] = symptom_indices.tolist()
                result["symptom_confidences"] = probs[0].cpu().numpy().tolist()
            
            except Exception as e:
                logger.warning(f"Symptom classification failed: {str(e)}")
        
        return result
    
    def _get_text_embeddings(self, text: str) -> torch.Tensor:
        """Get embeddings from transcribed text."""
        # For now, return dummy embeddings
        # In real implementation, use sentence transformer or BERT
        embeddings = torch.randn(1, 768).to(self.device)
        return embeddings


# ============================================================================
# BATCH INFERENCE
# ============================================================================

class BatchSpeechInference:
    """Batch processing for multiple audio files."""
    
    def __init__(
        self,
        inference_engine: SpeechInferenceEngine,
        batch_size: int = 8,
    ):
        """Initialize batch inference."""
        self.engine = inference_engine
        self.batch_size = batch_size
    
    def process_batch(
        self,
        audio_list: List[np.ndarray],
        sr: int = 16000,
    ) -> List[Dict]:
        """
        Process batch of audio files.
        
        Args:
            audio_list: List of audio waveforms
            sr: Sample rate
        
        Returns:
            List of results
        """
        results = []
        
        for i in tqdm(range(0, len(audio_list), self.batch_size)):
            batch = audio_list[i:i + self.batch_size]
            
            for audio in batch:
                result = self.engine.process_audio(audio, sr)
                results.append(result)
        
        return results
