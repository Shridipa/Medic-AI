"""
Training framework for medical image classification models.
Handles training loops, validation, checkpointing, and experiment tracking.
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
# TRAINING ENGINE
# ============================================================================

class TrainingEngine:
    """Training engine for medical image classification."""
    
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
        self.best_val_accuracy = 0.0
        self.training_history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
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
        correct = 0
        total = 0
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for images, labels, _ in progress_bar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = loss_fn(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            _, predictions = torch.max(outputs, 1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            progress_bar.set_postfix({
                "loss": loss.item(),
                "acc": correct / total,
            })
        
        epoch_loss = total_loss / len(dataloader)
        epoch_accuracy = correct / total
        
        return epoch_loss, epoch_accuracy
    
    def validate_epoch(
        self,
        dataloader: DataLoader,
        loss_fn: nn.Module,
    ) -> Tuple[float, float]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(dataloader, desc="Validating")
            
            for images, labels, _ in progress_bar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = loss_fn(outputs, labels)
                
                # Metrics
                total_loss += loss.item()
                _, predictions = torch.max(outputs, 1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
                
                progress_bar.set_postfix({
                    "loss": loss.item(),
                    "acc": correct / total,
                })
        
        epoch_loss = total_loss / len(dataloader)
        epoch_accuracy = correct / total
        
        return epoch_loss, epoch_accuracy
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        num_epochs: int = 100,
        learning_rate: float = 1e-4,
        early_stopping_patience: int = 15,
        model_name: str = "model",
    ):
        """
        Complete training loop with validation and early stopping.
        
        Args:
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            num_epochs: Number of epochs
            learning_rate: Learning rate
            early_stopping_patience: Early stopping patience
            model_name: Name for checkpoint saving
        """
        
        # Setup optimizer and scheduler
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        loss_fn = nn.CrossEntropyLoss()
        
        # Early stopping variables
        patience_counter = 0
        
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Model: {model_name} | Device: {self.device}")
        
        for epoch in range(num_epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"EPOCH {epoch+1}/{num_epochs}")
            logger.info(f"{'='*60}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_dataloader, optimizer, loss_fn)
            self.training_history["train_loss"].append(train_loss)
            self.training_history["train_accuracy"].append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate_epoch(val_dataloader, loss_fn)
            self.training_history["val_loss"].append(val_loss)
            self.training_history["val_accuracy"].append(val_acc)
            
            # Log metrics
            logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            
            # Update learning rate
            scheduler.step()
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_accuracy = val_acc
                patience_counter = 0
                self._save_checkpoint(model_name, epoch, val_acc)
                logger.info(f"✓ New best model saved (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                logger.info(f"No improvement ({patience_counter}/{early_stopping_patience})")
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                logger.info(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Training Complete!")
        logger.info(f"Best Validation Accuracy: {self.best_val_accuracy:.4f}")
        logger.info(f"{'='*60}\n")
    
    def _save_checkpoint(self, model_name: str, epoch: int, val_acc: float):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"{model_name}_epoch{epoch+1}_{val_acc:.4f}.pt"
        
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "val_accuracy": val_acc,
            "val_loss": self.best_val_loss,
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def save_history(self, model_name: str):
        """Save training history."""
        history_path = self.checkpoint_dir / f"{model_name}_history.json"
        
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        logger.info(f"Training history saved: {history_path}")


# ============================================================================
# INFERENCE ENGINE
# ============================================================================

class InferenceEngine:
    """Inference engine for predictions and explanations."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        class_names: List[str],
    ):
        self.model = model
        self.device = device
        self.class_names = class_names
        self.model.eval()
    
    def predict(
        self,
        images: torch.Tensor,
        return_confidence: bool = True,
    ) -> Tuple[List[str], np.ndarray]:
        """
        Predict class labels for images.
        
        Returns:
            predictions: List of class names
            confidences: Confidence scores
        """
        with torch.no_grad():
            images = images.to(self.device)
            outputs = self.model(images)
            probabilities = torch.softmax(outputs, dim=1)
            
            predictions = []
            confidences = []
            
            for prob in probabilities:
                class_idx = torch.argmax(prob).item()
                confidence = prob[class_idx].item()
                
                predictions.append(self.class_names[class_idx])
                confidences.append(confidence)
        
        return predictions, np.array(confidences)
    
    def predict_batch(self, dataloader: DataLoader) -> Tuple[List[str], np.ndarray, List[str]]:
        """Predict on entire batch."""
        all_predictions = []
        all_confidences = []
        all_filenames = []
        
        with torch.no_grad():
            for images, _, filenames in tqdm(dataloader, desc="Predicting"):
                preds, confs = self.predict(images)
                all_predictions.extend(preds)
                all_confidences.extend(confs)
                all_filenames.extend(filenames)
        
        return all_predictions, np.array(all_confidences), all_filenames
