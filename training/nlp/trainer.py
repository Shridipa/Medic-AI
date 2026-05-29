"""
Training framework for clinical NLP models.
Handles symptom classification, entity extraction, and disease correlation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm
import numpy as np

logger = logging.getLogger(__name__)


# ============================================================================
# SYMPTOM CLASSIFICATION TRAINER
# ============================================================================

class SymptomClassificationTrainer:
    """Trainer for symptom classification."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        checkpoint_dir: str = "./models/checkpoints",
    ):
        self.model = model
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_val_loss = float('inf')
        self.best_val_f1 = 0.0
        self.training_history = {
            "train_loss": [],
            "train_f1": [],
            "val_loss": [],
            "val_f1": [],
        }
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: optim.Optimizer,
        loss_fn: nn.Module,
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass
            logits, _ = self.model(input_ids, attention_mask)
            loss = loss_fn(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({"loss": loss.item()})
        
        # Compute F1 score
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        f1_score = self._compute_f1(all_labels, all_preds)
        
        return total_loss / len(dataloader), f1_score
    
    def validate_epoch(
        self,
        dataloader: DataLoader,
        loss_fn: nn.Module,
    ) -> Tuple[float, float]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            progress_bar = tqdm(dataloader, desc="Validating")
            
            for batch in progress_bar:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                logits, _ = self.model(input_ids, attention_mask)
                loss = loss_fn(logits, labels)
                
                total_loss += loss.item()
                preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
                
                progress_bar.set_postfix({"loss": loss.item()})
        
        # Compute F1 score
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        f1_score = self._compute_f1(all_labels, all_preds)
        
        return total_loss / len(dataloader), f1_score
    
    @staticmethod
    def _compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute micro-averaged F1 score."""
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        return f1
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 50,
        learning_rate: float = 2e-5,
        early_stopping_patience: int = 5,
        model_name: str = "symptom_classifier",
    ):
        """Complete training loop."""
        
        # Setup optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        loss_fn = nn.BCEWithLogitsLoss()  # Multi-label loss
        
        patience_counter = 0
        
        logger.info(f"Starting NLP training for {num_epochs} epochs")
        logger.info(f"Model: {model_name} | Device: {self.device}")
        
        for epoch in range(num_epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"EPOCH {epoch+1}/{num_epochs}")
            logger.info(f"{'='*60}")
            
            # Train
            train_loss, train_f1 = self.train_epoch(train_dataloader, optimizer, loss_fn)
            self.training_history["train_loss"].append(train_loss)
            self.training_history["train_f1"].append(train_f1)
            
            logger.info(f"Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")
            
            # Validate
            if val_dataloader:
                val_loss, val_f1 = self.validate_epoch(val_dataloader, loss_fn)
                self.training_history["val_loss"].append(val_loss)
                self.training_history["val_f1"].append(val_f1)
                
                logger.info(f"Val Loss:   {val_loss:.4f} | Val F1:   {val_f1:.4f}")
                
                # Check for improvement
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_val_f1 = val_f1
                    patience_counter = 0
                    self._save_checkpoint(model_name, epoch, val_f1)
                else:
                    patience_counter += 1
            
            scheduler.step()
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        logger.info(f"\nTraining Complete! Best F1: {self.best_val_f1:.4f}")
    
    def _save_checkpoint(self, model_name: str, epoch: int, f1_score: float):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"nlp_{model_name}_epoch{epoch+1}_{f1_score:.4f}.pt"
        
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "f1_score": f1_score,
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def save_history(self, model_name: str):
        """Save training history."""
        history_path = self.checkpoint_dir / f"nlp_{model_name}_history.json"
        
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        logger.info(f"Training history saved: {history_path}")


# ============================================================================
# NLP INFERENCE ENGINE
# ============================================================================

class CLINICALInferenceEngine:
    """Inference engine for clinical NLP predictions."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        tokenizer,
    ):
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.model.eval()
    
    def classify_symptoms(
        self,
        texts: List[str],
        symptom_names: List[str],
        threshold: float = 0.5,
    ) -> List[Dict]:
        """
        Classify symptoms in clinical texts.
        
        Args:
            texts: List of clinical text inputs
            symptom_names: List of symptom class names
            threshold: Classification threshold
        
        Returns:
            List of predictions with confidence scores
        """
        results = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                encoding = self.tokenizer(
                    text,
                    padding="max_length",
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                
                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)
                
                # Predict
                logits, embeddings = self.model(input_ids, attention_mask)
                probabilities = torch.sigmoid(logits)
                
                # Extract predictions
                predicted_symptoms = []
                confidences = {}
                
                for idx, prob in enumerate(probabilities[0].cpu().numpy()):
                    symptom_name = symptom_names[idx] if idx < len(symptom_names) else f"symptom_{idx}"
                    confidences[symptom_name] = float(prob)
                    
                    if prob > threshold:
                        predicted_symptoms.append({
                            "symptom": symptom_name,
                            "confidence": float(prob),
                        })
                
                # Sort by confidence
                predicted_symptoms.sort(key=lambda x: x["confidence"], reverse=True)
                
                results.append({
                    "text": text,
                    "predicted_symptoms": predicted_symptoms,
                    "all_confidences": confidences,
                    "embedding": embeddings[0].cpu().numpy(),
                })
        
        return results
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Extract medical entities from text."""
        # Placeholder for entity extraction
        return [
            {"entity": "symptom", "text": "cough", "start": 0, "end": 5},
        ]
