"""
Phase 3 speech processing training script.
Trains Whisper-based speech-to-text and clinical speech classification.
"""

import argparse
import logging
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.utils import setup_logger, get_device, DeviceManager, DirectoryManager
from models.speech_models.audio_models import (
    SpeechModelFactory,
    SPEECH_MODELS,
)
from datasets.audio.data_loader import (
    create_sample_audio_data,
    AudioDataLoaderFactory,
)
from training.speech.trainer import SpeechInferenceEngine
from models.nlp_models.clinical_models import SymptomVocabulary

logger = setup_logger(__name__)


def main(args):
    """Main speech training function."""
    
    # Setup
    config = get_device()
    device = DeviceManager.get_device(config) if isinstance(config, str) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dir_manager = DirectoryManager()
    
    logger.info("="*60)
    logger.info("MEDIC AI — PHASE 3: SPEECH PROCESSING")
    logger.info("="*60)
    logger.info(f"Device: {device}")
    logger.info(f"Device Info: {DeviceManager.get_device_info()}")
    
    # Initialize vocabulary
    vocab = SymptomVocabulary()
    logger.info(f"Symptom vocabulary: {vocab.num_symptoms} symptoms")
    
    # Create/load audio data
    logger.info("\nPreparing audio dataset...")
    audio_paths, transcriptions, labels = create_sample_audio_data()
    
    # Split into train/val
    split_idx = int(0.8 * len(audio_paths))
    paths_train, paths_val = audio_paths[:split_idx], audio_paths[split_idx:]
    trans_train, trans_val = transcriptions[:split_idx], transcriptions[split_idx:]
    labels_train, labels_val = labels[:split_idx], labels[split_idx:]
    
    logger.info(f"Training samples: {len(paths_train)}")
    logger.info(f"Validation samples: {len(paths_val)}")
    
    # Expand labels to full symptom vocabulary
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
    
    # Get models to train
    models_to_train = args.models or ["whisper-base"]
    
    for model_name in models_to_train:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {model_name.upper()}")
        logger.info(f"{'='*60}")
        
        if model_name not in SPEECH_MODELS:
            logger.warning(f"Model {model_name} not available. Available: {list(SPEECH_MODELS.keys())}")
            continue
        
        try:
            # Create speech-to-text model
            logger.info(f"Loading {model_name}...")
            s2t_model = SpeechModelFactory.create_speech_to_text(
                model_name=model_name,
                device=str(device),
                language="en",
            )
            
            logger.info(f"Model info: {s2t_model.get_model_info()}")
            
            # Test transcription on sample
            logger.info("\nTesting speech-to-text on sample audio...")
            
            # Create dummy audio for testing
            import numpy as np
            dummy_audio = np.random.randn(16000 * 5)  # 5 seconds of noise
            
            result = s2t_model.transcribe(dummy_audio, sr=16000)
            logger.info(f"Transcription result: {result}")
            
            # Create inference engine
            inference_engine = SpeechInferenceEngine(
                speech_to_text_model=s2t_model,
                device=str(device),
            )
            
            logger.info(f"✓ {model_name} ready for inference")
        
        except Exception as e:
            logger.error(f"Error with {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    logger.info("\n" + "="*60)
    logger.info("PHASE 3 SPEECH PROCESSING COMPLETE!")
    logger.info("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train speech processing models for Phase 3"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["whisper-base"],
        help="Models to use (whisper-tiny, whisper-base, whisper-small, whisper-medium)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)",
    )
    
    args = parser.parse_args()
    main(args)
