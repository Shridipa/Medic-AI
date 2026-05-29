"""
Phase 4 multimodal training script.
Trains multimodal fusion models combining image, text, and speech.
"""

import argparse
import logging
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.utils import setup_logger, get_device, DeviceManager
from models.multimodal.fusion_models import MultimodalFactory
from datasets.multimodal.data_loader import create_sample_multimodal_data, MultimodalDataLoader
from training.multimodal.trainer import MultimodalTrainer, MultimodalInferenceEngine
from models.nlp_models.clinical_models import SymptomVocabulary

logger = setup_logger(__name__)


def main(args):
    """Main multimodal training function."""
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info("="*60)
    logger.info("MEDIC AI — PHASE 4: MULTIMODAL FUSION")
    logger.info("="*60)
    logger.info(f"Device: {device}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    
    # Initialize vocabulary
    vocab = SymptomVocabulary()
    logger.info(f"Symptom vocabulary: {vocab.num_symptoms} symptoms")
    
    # Create/load multimodal data
    logger.info("\nPreparing multimodal dataset...")
    image_data, text_emb, labels, speech_emb = create_sample_multimodal_data(
        num_samples=16,
        include_speech=True
    )
    
    # Split into train/val
    split_idx = int(0.8 * len(image_data))
    
    train_loader = MultimodalDataLoader.create_dataloader(
        image_data=image_data[:split_idx],
        text_embeddings=text_emb[:split_idx],
        labels=labels[:split_idx],
        speech_embeddings=speech_emb[:split_idx],
        batch_size=args.batch_size,
        shuffle=True,
    )
    
    val_loader = MultimodalDataLoader.create_dataloader(
        image_data=image_data[split_idx:],
        text_embeddings=text_emb[split_idx:],
        labels=labels[split_idx:],
        speech_embeddings=speech_emb[split_idx:],
        batch_size=args.batch_size,
        shuffle=False,
    )
    
    logger.info(f"Training samples: {len(image_data[:split_idx])}")
    logger.info(f"Validation samples: {len(image_data[split_idx:])}")
    
    # Create model
    logger.info(f"\nCreating model: {args.model}")
    model = MultimodalFactory.create_multimodal_classifier(
        model_name=args.model,
        num_symptoms=vocab.num_symptoms,
        device=str(device)
    )
    
    # Create trainer
    trainer = MultimodalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=str(device),
    )
    
    # Train
    logger.info(f"\nStarting training for {args.epochs} epochs...")
    best_f1 = trainer.train(
        epochs=args.epochs,
        early_stopping_patience=5
    )
    
    logger.info(f"Best F1-score: {best_f1:.4f}")
    
    # Create inference engine
    logger.info("\nInitializing inference engine...")
    inference_engine = MultimodalInferenceEngine(
        model=model,
        device=str(device),
        symptom_vocab=vocab
    )
    
    # Test inference
    logger.info("\nTesting multimodal inference...")
    test_image = torch.randn(1, 3, 224, 224).to(device)
    test_text = torch.randn(1, 512, 768).to(device)
    test_speech = torch.randn(1, 128, 1280).to(device)
    
    prediction = inference_engine.predict(
        image=test_image,
        text=test_text,
        speech=test_speech,
        confidence_threshold=0.5
    )
    
    logger.info(f"Predicted symptoms: {prediction['predicted_symptoms'][:5]}")
    logger.info(f"Top modality contribution: {max(prediction['modality_contributions'].items(), key=lambda x: x[1])}")
    
    logger.info("\n" + "="*60)
    logger.info("PHASE 4 MULTIMODAL TRAINING COMPLETE!")
    logger.info("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train multimodal fusion models for Phase 4"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="fusion_3modal",
        choices=["fusion_2modal", "fusion_3modal"],
        help="Multimodal model architecture"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    
    args = parser.parse_args()
    main(args)
