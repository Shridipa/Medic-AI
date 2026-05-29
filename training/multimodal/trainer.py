"""
Phase 4: Multimodal Training Engine
Trains multimodal fusion models combining image, text, and speech.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
from typing import Dict, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class MultimodalTrainer:
    """Trainer for multimodal fusion models."""
    
    def __init__(self, model: nn.Module, train_loader, val_loader,
                 device: str = 'cuda', checkpoint_dir: str = 'checkpoints/multimodal/'):
        """
        Initialize trainer.
        
        Args:
            model: Multimodal fusion classifier
            train_loader: Training dataloader
            val_loader: Validation dataloader
            device: Device ('cuda' or 'cpu')
            checkpoint_dir: Directory to save checkpoints
        """
        
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function (multi-label)
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizer
        self.optimizer = AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
        
        # Learning rate scheduler
        self.scheduler = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_f1': [],
        }
        
        logger.info(f"Trainer initialized on {device}")
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Get inputs
            images = batch['image'].to(self.device)
            texts = batch['text'].to(self.device)
            labels = batch['labels'].to(self.device)
            speech = batch.get('speech', None)
            if speech is not None:
                speech = speech.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(images, texts, speech)
            logits = output['logits']
            
            # Loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 10 == 0:
                logger.info(f"  Batch {batch_idx + 1}/{len(self.train_loader)}: loss={loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        
        if self.scheduler:
            self.scheduler.step()
        
        return avg_loss
    
    def validate(self) -> Tuple[float, float]:
        """Validate on validation set."""
        
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # Get inputs
                images = batch['image'].to(self.device)
                texts = batch['text'].to(self.device)
                labels = batch['labels'].to(self.device)
                speech = batch.get('speech', None)
                if speech is not None:
                    speech = speech.to(self.device)
                
                # Forward pass
                output = self.model(images, texts, speech)
                logits = output['logits']
                
                # Loss
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # Predictions
                preds = (torch.sigmoid(logits) > 0.5).float()
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Calculate F1-score
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        tp = (all_preds * all_labels).sum()
        fp = (all_preds * (1 - all_labels)).sum()
        fn = ((1 - all_preds) * all_labels).sum()
        
        f1 = tp / (tp + 0.5 * (fp + fn) + 1e-8)
        
        return avg_loss, f1.item()
    
    def train(self, epochs: int = 20, early_stopping_patience: int = 5) -> float:
        """
        Train the model.
        
        Args:
            epochs: Number of epochs
            early_stopping_patience: Patience for early stopping
        
        Returns:
            Best F1-score
        """
        
        # Initialize scheduler
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        
        best_f1 = 0.0
        patience_counter = 0
        
        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Early stopping patience: {early_stopping_patience}")
        
        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch()
            logger.info(f"Train loss: {train_loss:.4f}")
            
            # Validate
            val_loss, val_f1 = self.validate()
            logger.info(f"Validation loss: {val_loss:.4f}, F1: {val_f1:.4f}")
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_f1'].append(val_f1)
            
            # Save checkpoint if improved
            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_counter = 0
                self._save_checkpoint(epoch, val_f1)
                logger.info(f"✓ Checkpoint saved (F1: {val_f1:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping triggered (patience: {patience_counter})")
                    break
        
        logger.info(f"\nTraining complete!")
        logger.info(f"Best F1-score: {best_f1:.4f}")
        
        return best_f1
    
    def _save_checkpoint(self, epoch: int, f1_score: float):
        """Save model checkpoint."""
        
        checkpoint = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'best_f1': f1_score,
        }
        
        checkpoint_path = self.checkpoint_dir / f"multimodal_epoch{epoch}_f1{f1_score:.4f}.pth"
        torch.save(checkpoint, checkpoint_path)


class MultimodalInferenceEngine:
    """Inference engine for multimodal predictions."""
    
    def __init__(self, model: nn.Module, device: str = 'cuda',
                 symptom_vocab=None):
        """
        Initialize inference engine.
        
        Args:
            model: Trained multimodal model
            device: Device for inference
            symptom_vocab: Optional symptom vocabulary
        """
        
        self.model = model.to(device)
        self.device = device
        self.symptom_vocab = symptom_vocab
        
        self.model.eval()
        logger.info(f"Inference engine initialized on {device}")
    
    def predict(self, image: torch.Tensor, text: torch.Tensor,
                speech: Optional[torch.Tensor] = None,
                confidence_threshold: float = 0.5) -> Dict:
        """
        Make predictions on multimodal input.
        
        Args:
            image: (1, 3, H, W) image tensor
            text: (1, seq_len, 768) text embeddings
            speech: Optional (1, seq_len, 1280) speech embeddings
            confidence_threshold: Threshold for symptom classification
        
        Returns:
            Dict with predictions and analysis
        """
        
        image = image.to(self.device)
        text = text.to(self.device)
        if speech is not None:
            speech = speech.to(self.device)
        
        with torch.no_grad():
            output = self.model(image, text, speech)
        
        logits = output['logits'].cpu()
        probs = torch.sigmoid(logits)
        fused_features = output['fused_features'].cpu()
        modality_weights = output['modality_weights'].cpu()
        
        # Get predictions
        predictions = (probs > confidence_threshold).float()
        
        # Get symptom names
        predicted_symptoms = []
        confidences = []
        
        if self.symptom_vocab:
            symptom_list = self.symptom_vocab.get_symptom_names()
        else:
            symptom_list = [f"symptom_{i}" for i in range(logits.shape[-1])]
        
        for idx, (pred, prob) in enumerate(zip(predictions[0], probs[0])):
            if pred == 1:
                predicted_symptoms.append(symptom_list[idx])
                confidences.append(prob.item())
        
        # Sort by confidence
        sorted_pairs = sorted(zip(predicted_symptoms, confidences), key=lambda x: x[1], reverse=True)
        predicted_symptoms = [s for s, _ in sorted_pairs]
        confidences = [c for _, c in sorted_pairs]
        
        # Modality contribution
        modality_contrib = modality_weights[0].tolist()
        modality_names = ['Image', 'Text', 'Speech'] if speech is not None else ['Image', 'Text']
        
        result = {
            'predicted_symptoms': predicted_symptoms,
            'confidences': confidences,
            'modality_contributions': {
                name: weight for name, weight in zip(modality_names, modality_contrib)
            },
            'all_logits': logits[0].tolist(),
            'all_probs': probs[0].tolist(),
            'fused_features': fused_features[0].tolist(),
        }
        
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    from models.multimodal.fusion_models import MultimodalFactory
    from datasets.multimodal.data_loader import create_sample_multimodal_data, MultimodalDataLoader
    
    # Create sample data
    image_data, text_emb, labels, speech_emb = create_sample_multimodal_data(num_samples=16)
    
    # Create dataloaders
    train_loader = MultimodalDataLoader.create_dataloader(
        image_data=image_data[:12],
        text_embeddings=text_emb[:12],
        labels=labels[:12],
        speech_embeddings=speech_emb[:12],
        batch_size=4,
        shuffle=True,
    )
    
    val_loader = MultimodalDataLoader.create_dataloader(
        image_data=image_data[12:],
        text_embeddings=text_emb[12:],
        labels=labels[12:],
        speech_embeddings=speech_emb[12:],
        batch_size=4,
        shuffle=False,
    )
    
    # Create model
    model = MultimodalFactory.create_multimodal_classifier(
        model_name='fusion_3modal',
        device='cpu'
    )
    
    # Create trainer
    trainer = MultimodalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device='cpu',
    )
    
    # Train
    best_f1 = trainer.train(epochs=5, early_stopping_patience=3)
    print(f"Best F1: {best_f1:.4f}")
    
    # Inference
    inference_engine = MultimodalInferenceEngine(model=model, device='cpu')
    
    # Make prediction
    test_image = torch.randn(1, 3, 224, 224)
    test_text = torch.randn(1, 512, 768)
    test_speech = torch.randn(1, 128, 1280)
    
    prediction = inference_engine.predict(test_image, test_text, test_speech)
    print(f"Predicted symptoms: {prediction['predicted_symptoms']}")
    print(f"Modality contributions: {prediction['modality_contributions']}")
