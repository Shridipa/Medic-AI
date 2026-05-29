"""
Phase 3 Speech Processing: Comprehensive validation test suite.
Tests all speech components without requiring training.
"""

import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from models.speech_models.audio_models import (
    AudioPreprocessor,
    SpeechToTextModel,
    ClinicalSpeechClassifier,
    SpeechModelFactory,
    SPEECH_MODELS,
)
from datasets.audio.data_loader import (
    AudioDataset,
    create_sample_audio_data,
    AudioDataLoaderFactory,
)
from training.speech.trainer import (
    SpeechClassificationTrainer,
    SpeechInferenceEngine,
    BatchSpeechInference,
)
from models.nlp_models.clinical_models import SymptomVocabulary


def test_import_phase3():
    """Test 1: Verify all Phase 3 modules import successfully."""
    print("\n" + "="*60)
    print("TEST 1: Import Validation (Phase 3)")
    print("="*60)
    
    try:
        # Test imports
        assert AudioPreprocessor is not None
        assert SpeechToTextModel is not None
        assert ClinicalSpeechClassifier is not None
        assert SpeechModelFactory is not None
        assert AudioDataset is not None
        assert SpeechInferenceEngine is not None
        
        print("✓ All Phase 3 modules imported successfully")
        return True
    
    except Exception as e:
        print(f"✗ Import error: {str(e)}")
        return False


def test_speech_models_availability():
    """Test 2: Verify speech model definitions."""
    print("\n" + "="*60)
    print("TEST 2: Speech Models Availability")
    print("="*60)
    
    try:
        # Check available models
        expected_models = [
            "whisper-tiny",
            "whisper-base",
            "whisper-small",
            "whisper-medium",
        ]
        
        for model in expected_models:
            assert model in SPEECH_MODELS, f"Missing model: {model}"
            print(f"✓ {model}: {SPEECH_MODELS[model]['params']} parameters")
        
        print(f"✓ All {len(expected_models)} speech models available")
        return True
    
    except Exception as e:
        print(f"✗ Model availability error: {str(e)}")
        return False


def test_audio_preprocessing():
    """Test 3: Audio preprocessing functionality."""
    print("\n" + "="*60)
    print("TEST 3: Audio Preprocessing")
    print("="*60)
    
    try:
        # Create dummy audio
        sr = 16000
        duration = 5
        dummy_audio = np.random.randn(sr * duration)
        
        # Test normalization
        normalized = AudioPreprocessor.normalize_audio(dummy_audio, sr)
        assert normalized.shape == dummy_audio.shape
        assert np.max(np.abs(normalized)) <= 1.0
        print("✓ Audio normalization: PASS")
        
        # Test silence removal (should not crash)
        # Note: actual silence detection may or may not remove samples
        result = AudioPreprocessor.remove_silence(dummy_audio, sr)
        assert isinstance(result, np.ndarray)
        print("✓ Silence removal: PASS")
        
        # Test augmentation
        augmented = AudioPreprocessor.augment_audio(dummy_audio, sr)
        assert augmented.shape == dummy_audio.shape
        print("✓ Audio augmentation: PASS")
        
        return True
    
    except Exception as e:
        print(f"✗ Preprocessing error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_speech_to_text_model():
    """Test 4: Speech-to-text model instantiation."""
    print("\n" + "="*60)
    print("TEST 4: Speech-to-Text Model")
    print("="*60)
    
    try:
        device = "cpu"  # Use CPU for testing
        
        # Create model
        model = SpeechModelFactory.create_speech_to_text(
            model_name="whisper-tiny",
            device=device,
            language="en",
        )
        
        print(f"✓ Model loaded: {model.model_name}")
        
        # Get model info
        info = model.get_model_info()
        assert "model" in info
        assert "device" in info
        assert "language" in info
        print(f"✓ Model info: {info}")
        
        return True
    
    except Exception as e:
        print(f"✗ Speech-to-text error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_clinical_speech_classifier():
    """Test 5: Clinical speech classifier instantiation."""
    print("\n" + "="*60)
    print("TEST 5: Clinical Speech Classifier")
    print("="*60)
    
    try:
        # Get symptom vocabulary
        vocab = SymptomVocabulary()
        num_symptoms = vocab.num_symptoms
        
        device = "cpu"
        
        # Create classifier
        classifier = ClinicalSpeechClassifier(
            num_symptoms=num_symptoms,
            dropout=0.3,
            device=device,
        )
        
        print(f"✓ Classifier created for {num_symptoms} symptoms")
        
        # Test forward pass
        classifier.eval()
        with torch.no_grad():
            # Create dummy embeddings (batch_size=2, embedding_dim=768)
            dummy_embeddings = torch.randn(2, 768)
            logits = classifier(dummy_embeddings)
            
            assert logits.shape == (2, num_symptoms)
            print(f"✓ Forward pass: input shape (2, 768) → output shape {logits.shape}")
        
        return True
    
    except Exception as e:
        print(f"✗ Classifier error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_audio_dataset():
    """Test 6: Audio dataset functionality."""
    print("\n" + "="*60)
    print("TEST 6: Audio Dataset")
    print("="*60)
    
    try:
        # Create sample data
        audio_paths, transcriptions, labels = create_sample_audio_data()
        
        print(f"✓ Created {len(audio_paths)} sample audio files")
        print(f"✓ Sample transcriptions: {len(transcriptions)}")
        print(f"✓ Sample labels: {len(labels)}")
        
        # Create dataset
        vocab = SymptomVocabulary()
        
        dataset = AudioDataset(
            audio_paths=audio_paths,
            transcriptions=transcriptions,
            symptom_labels=labels,
            vocab=vocab,
            max_duration=30,
            sr=16000,
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Get a sample
        if len(dataset) > 0:
            sample = dataset[0]
            assert "audio" in sample or "waveform" in sample
            assert "transcription" in sample
            assert "label" in sample
            print(f"✓ Sample structure valid")
        
        return True
    
    except Exception as e:
        print(f"✗ Dataset error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_inference_engine():
    """Test 7: Speech inference engine."""
    print("\n" + "="*60)
    print("TEST 7: Inference Engine")
    print("="*60)
    
    try:
        device = "cpu"
        
        # Create speech-to-text model
        s2t_model = SpeechModelFactory.create_speech_to_text(
            model_name="whisper-tiny",
            device=device,
            language="en",
        )
        
        # Create inference engine
        engine = SpeechInferenceEngine(
            speech_to_text_model=s2t_model,
            device=device,
        )
        
        print(f"✓ Inference engine created")
        
        # Create dummy audio
        dummy_audio = np.random.randn(16000 * 3)  # 3 seconds
        
        # Test audio processing
        result = engine.process_audio(
            audio=dummy_audio,
            sr=16000,
            symptom_threshold=0.5,
        )
        
        assert "transcription" in result
        assert "symptoms" in result
        print(f"✓ Audio processing complete")
        print(f"  - Transcription available: {bool(result.get('transcription'))}")
        
        return True
    
    except Exception as e:
        print(f"✗ Inference engine error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_batch_inference():
    """Test 8: Batch speech inference."""
    print("\n" + "="*60)
    print("TEST 8: Batch Inference")
    print("="*60)
    
    try:
        device = "cpu"
        
        # Create model
        s2t_model = SpeechModelFactory.create_speech_to_text(
            model_name="whisper-tiny",
            device=device,
        )
        
        # Create batch inference engine
        batch_engine = BatchSpeechInference(
            speech_to_text_model=s2t_model,
            device=device,
            batch_size=2,
        )
        
        print(f"✓ Batch inference engine created")
        
        # Create dummy audio files
        audio_files = [
            np.random.randn(16000 * 2),  # 2 seconds
            np.random.randn(16000 * 3),  # 3 seconds
        ]
        
        # Process batch
        results = batch_engine.process_batch(
            audio_list=audio_files,
            sr=16000,
        )
        
        assert len(results) == len(audio_files)
        print(f"✓ Batch processed: {len(results)} samples")
        
        return True
    
    except Exception as e:
        print(f"✗ Batch inference error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_backend_endpoints():
    """Test 9: Backend endpoint definitions."""
    print("\n" + "="*60)
    print("TEST 9: Backend Speech Endpoints")
    print("="*60)
    
    try:
        # Import endpoints
        from backend.speech_endpoints import router
        
        # Check that router is defined
        assert router is not None
        print(f"✓ Speech router imported")
        
        # Check routes
        routes = router.routes
        assert len(routes) > 0
        print(f"✓ {len(routes)} endpoints defined")
        
        # List endpoint names
        for route in routes:
            print(f"  - {route.path}")
        
        return True
    
    except Exception as e:
        print(f"✗ Endpoint error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Phase 3 tests."""
    print("\n" + "="*70)
    print(" MEDIC AI — PHASE 3: SPEECH PROCESSING TEST SUITE")
    print("="*70)
    
    tests = [
        ("Import Validation", test_import_phase3),
        ("Speech Models", test_speech_models_availability),
        ("Audio Preprocessing", test_audio_preprocessing),
        ("Speech-to-Text Model", test_speech_to_text_model),
        ("Clinical Classifier", test_clinical_speech_classifier),
        ("Audio Dataset", test_audio_dataset),
        ("Inference Engine", test_inference_engine),
        ("Batch Inference", test_batch_inference),
        ("Backend Endpoints", test_backend_endpoints),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n✗ FATAL ERROR in {test_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            results[test_name] = False
    
    # Summary
    print("\n" + "="*70)
    print(" TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
