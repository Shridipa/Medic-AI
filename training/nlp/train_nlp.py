"""
Phase 2 — NLP training script for symptom classification.
Trains BioBERT for clinical text understanding.
"""

import argparse
import logging
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.utils import setup_logger, get_config, DeviceManager, DirectoryManager
from models.nlp_models.clinical_models import (
    CLINICALModelFactory,
    SymptomVocabulary,
    CLINICAL_MODELS,
)
from datasets.clinical_text.data_loader import (
    ClinicalDataLoaderFactory,
    create_sample_symptom_data,
)
from training.nlp.trainer import SymptomClassificationTrainer, CLINICALInferenceEngine

logger = setup_logger(__name__)


def main(args):
    """Main NLP training function."""
    
    # Setup
    config = get_config()
    device = DeviceManager.get_device(config.get("training.device"))
    dir_manager = DirectoryManager()
    
    logger.info("="*60)
    logger.info("MEDIC AI — PHASE 2: NLP SYMPTOM UNDERSTANDING")
    logger.info("="*60)
    logger.info(f"Device: {device}")
    logger.info(f"Device Info: {DeviceManager.get_device_info()}")
    
    # Initialize vocabulary
    vocab = SymptomVocabulary()
    logger.info(f"Symptom vocabulary: {vocab.num_symptoms} symptoms")
    logger.info(f"Disease vocabulary: {vocab.num_diseases} diseases")
    
    # Create/load data
    logger.info("\nPreparing dataset...")
    texts, labels = create_sample_symptom_data()
    
    # Split into train/val
    split_idx = int(0.8 * len(texts))
    texts_train, texts_val = texts[:split_idx], texts[split_idx:]
    labels_train, labels_val = labels[:split_idx], labels[split_idx:]
    
    logger.info(f"Training samples: {len(texts_train)}")
    logger.info(f"Validation samples: {len(texts_val)}")
    
    # Expand labels to full symptom vocabulary size
    full_labels_train = []
    full_labels_val = []
    
    for label_list in labels_train:
        full_label = [0] * vocab.num_symptoms
        for idx in label_list:
            if idx < len(full_label):
                full_label[idx] = 1
        full_labels_train.append(full_label)
    
    for label_list in labels_val:
        full_label = [0] * vocab.num_symptoms
        for idx in label_list:
            if idx < len(full_label):
                full_label[idx] = 1
        full_labels_val.append(full_label)
    
    # Train models
    models_to_train = args.models or ["biobert"]
    
    for model_name in models_to_train:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {model_name.upper()} for symptom classification")
        logger.info(f"{'='*60}")
        
        if model_name not in CLINICAL_MODELS:
            logger.warning(f"Model {model_name} not available. Available: {list(CLINICAL_MODELS.keys())}")
            continue
        
        # Create dataloaders
        dataloaders = ClinicalDataLoaderFactory.create_symptom_dataloaders(
            texts_train=texts_train,
            labels_train=full_labels_train,
            texts_val=texts_val,
            labels_val=full_labels_val,
            tokenizer_name=CLINICAL_MODELS[model_name]["model_name"],
            batch_size=args.batch_size or 16,
        )
        
        # Create model
        model = CLINICALModelFactory.create_symptom_classifier(
            model_name=model_name,
            num_symptoms=vocab.num_symptoms,
            device=device,
        )
        
        logger.info(f"Model Info: {model.get_model_info()}")
        
        # Create trainer
        trainer = SymptomClassificationTrainer(
            model=model,
            device=device,
            checkpoint_dir=str(dir_manager.get_path("models")),
        )
        
        # Train
        num_epochs = args.epochs or 20
        learning_rate = args.lr or 2e-5
        
        trainer.train(
            train_dataloader=dataloaders["train"],
            val_dataloader=dataloaders.get("val"),
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            early_stopping_patience=5,
            model_name=model_name,
        )
        
        # Save history
        trainer.save_history(model_name)
        
        # Test inference
        logger.info(f"\nTesting inference on {model_name}...")
        
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            CLINICAL_MODELS[model_name]["model_name"]
        )
        
        inference_engine = CLINICALInferenceEngine(
            model=model,
            device=device,
            tokenizer=tokenizer,
        )
        
        # Test predictions
        test_texts = [
            "Patient has severe cough and shortness of breath",
            "High fever with chills and fatigue",
        ]
        
        results = inference_engine.classify_symptoms(
            texts=test_texts,
            symptom_names=vocab.SYMPTOM_LIST,
            threshold=0.3,
        )
        
        for result in results:
            logger.info(f"Text: {result['text']}")
            logger.info(f"Predicted symptoms: {result['predicted_symptoms']}")
    
    logger.info("\n" + "="*60)
    logger.info("PHASE 2 TRAINING COMPLETE!")
    logger.info("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train NLP models for symptom classification"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["biobert"],
        help="Models to train (biobert, clinicalbert, distilbert, pubmedbert)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size",
    )
    
    args = parser.parse_args()
    main(args)
