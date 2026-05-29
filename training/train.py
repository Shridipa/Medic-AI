"""
Phase 1 — Main training script for medical image classification.
Trains ResNet50, EfficientNet, and Vision Transformer models.
"""

import argparse
import logging
import torch
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.utils import setup_logger, get_config, DeviceManager, DirectoryManager
from datasets.data_loader import DataLoaderFactory, DatasetStatistics
from models.architectures.image_models import ModelFactory
from training.trainer import TrainingEngine
from evaluation.metrics import TestEvaluator

logger = setup_logger(__name__)


def main(args):
    """Main training function."""
    
    # Setup
    config = get_config()
    device = DeviceManager.get_device(config.get("training.device"))
    dir_manager = DirectoryManager()
    
    logger.info("="*60)
    logger.info("MEDIC AI — PHASE 1: MEDICAL IMAGE CLASSIFICATION")
    logger.info("="*60)
    logger.info(f"Device: {device}")
    logger.info(f"Device Info: {DeviceManager.get_device_info()}")
    
    # Create dataloaders
    logger.info("\nLoading datasets...")
    class_names = config.get("datasets.phase1.classes")
    dataset_path = config.get("datasets.phase1.path")
    image_size = config.get("datasets.phase1.image_size")
    batch_size = config.get("training.batch_size")
    
    dataloaders = DataLoaderFactory.create_dataloaders(
        data_dir=dataset_path,
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
    )
    
    # Print dataset statistics
    DatasetStatistics.print_dataset_info(dataset_path, class_names)
    
    # Train models
    models_to_train = args.models or ["resnet50", "efficientnet", "vit"]
    
    for model_name in models_to_train:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {model_name.upper()}")
        logger.info(f"{'='*60}")
        
        # Create model
        model = ModelFactory.create_model(
            model_name=model_name,
            num_classes=len(class_names),
            pretrained=True,
            device=device,
        )
        
        logger.info(f"Model Info: {model.get_model_info()}")
        
        # Create trainer
        trainer = TrainingEngine(
            model=model,
            device=device,
            checkpoint_dir=str(dir_manager.get_path("models")),
        )
        
        # Train
        num_epochs = args.epochs or config.get("training.num_epochs")
        learning_rate = args.lr or config.get("training.learning_rate")
        
        trainer.train(
            train_dataloader=dataloaders["train"],
            val_dataloader=dataloaders["val"],
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            early_stopping_patience=config.get("training.early_stopping_patience"),
            model_name=model_name,
        )
        
        # Save training history
        trainer.save_history(model_name)
        
        # Evaluate on test set
        logger.info(f"\nEvaluating {model_name} on test set...")
        TestEvaluator.evaluate(
            model=model,
            test_dataloader=dataloaders["test"],
            device=device,
            class_names=class_names,
            output_dir=str(dir_manager.get_path("results")),
        )
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train medical image classification models"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["resnet50", "efficientnet", "vit"],
        help="Models to train",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size",
    )
    
    args = parser.parse_args()
    main(args)
