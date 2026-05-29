"""
Phase 4 Multimodal: Comprehensive validation test suite.
Tests all multimodal components without requiring training.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import logging

from models.multimodal.fusion_models import (
    MultiHeadAttention,
    CrossModalAttention,
    ImageFeatureExtractor,
    TextFeatureExtractor,
    SpeechFeatureExtractor,
    MultimodalFusionClassifier,
    MultimodalFactory,
)
from datasets.multimodal.data_loader import (
    MultimodalDataset,
    create_sample_multimodal_data,
    MultimodalDataLoader,
)
from training.multimodal.trainer import (
    MultimodalTrainer,
    MultimodalInferenceEngine,
)


logger = logging.getLogger(__name__)


def test_import_phase4():
    """Test 1: Verify all Phase 4 modules import successfully."""
    print("\n" + "="*60)
    print("TEST 1: Import Validation (Phase 4)")
    print("="*60)
    
    try:
        assert MultiHeadAttention is not None
        assert CrossModalAttention is not None
        assert ImageFeatureExtractor is not None
        assert TextFeatureExtractor is not None
        assert SpeechFeatureExtractor is not None
        assert MultimodalFusionClassifier is not None
        assert MultimodalFactory is not None
        
        print("✓ All Phase 4 modules imported successfully")
        return True
    
    except Exception as e:
        print(f"✗ Import error: {str(e)}")
        return False


def test_attention_mechanisms():
    """Test 2: Multi-head and cross-modal attention."""
    print("\n" + "="*60)
    print("TEST 2: Attention Mechanisms")
    print("="*60)
    
    try:
        device = "cpu"
        batch_size = 2
        seq_len = 10
        hidden_dim = 512
        
        # Multi-head attention
        mha = MultiHeadAttention(hidden_dim=hidden_dim, num_heads=8).to(device)
        
        query = torch.randn(batch_size, seq_len, hidden_dim).to(device)
        key = torch.randn(batch_size, seq_len, hidden_dim).to(device)
        value = torch.randn(batch_size, seq_len, hidden_dim).to(device)
        
        output, weights = mha(query, key, value)
        assert output.shape == (batch_size, seq_len, hidden_dim)
        assert weights.shape[0] == batch_size
        print("✓ Multi-head attention: PASS")
        
        # Cross-modal attention
        cma = CrossModalAttention(hidden_dim=hidden_dim, num_heads=8).to(device)
        
        image_feat = torch.randn(batch_size, 1, hidden_dim).to(device)
        text_feat = torch.randn(batch_size, seq_len, hidden_dim).to(device)
        speech_feat = torch.randn(batch_size, seq_len, hidden_dim).to(device)
        
        fusion_out = cma(image_feat, text_feat, speech_feat)
        assert 'fused_features' in fusion_out
        assert fusion_out['fused_features'].shape[-1] == hidden_dim
        print("✓ Cross-modal attention: PASS")
        
        return True
    
    except Exception as e:
        print(f"✗ Attention error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_extractors():
    """Test 3: Feature extractors for each modality."""
    print("\n" + "="*60)
    print("TEST 3: Feature Extractors")
    print("="*60)
    
    try:
        device = "cpu"
        batch_size = 2
        hidden_dim = 512
        
        # Image extractor
        img_extractor = ImageFeatureExtractor(hidden_dim=hidden_dim).to(device)
        image = torch.randn(batch_size, 3, 224, 224).to(device)
        img_feat = img_extractor(image)
        assert img_feat.shape == (batch_size, 1, hidden_dim)
        print("✓ Image feature extractor: PASS")
        
        # Text extractor
        text_extractor = TextFeatureExtractor(hidden_dim=hidden_dim).to(device)
        text = torch.randn(batch_size, 512, 768).to(device)
        text_feat = text_extractor(text)
        assert text_feat.shape == (batch_size, 512, hidden_dim)
        print("✓ Text feature extractor: PASS")
        
        # Speech extractor
        speech_extractor = SpeechFeatureExtractor(hidden_dim=hidden_dim).to(device)
        speech = torch.randn(batch_size, 128, 1280).to(device)
        speech_feat = speech_extractor(speech)
        assert speech_feat.shape == (batch_size, 128, hidden_dim)
        print("✓ Speech feature extractor: PASS")
        
        return True
    
    except Exception as e:
        print(f"✗ Feature extractor error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_multimodal_classifier():
    """Test 4: Multimodal fusion classifier."""
    print("\n" + "="*60)
    print("TEST 4: Multimodal Fusion Classifier")
    print("="*60)
    
    try:
        device = "cpu"
        batch_size = 2
        num_symptoms = 46
        
        # Create model
        model = MultimodalFusionClassifier(
            hidden_dim=512,
            num_symptoms=num_symptoms,
            use_speech=True
        ).to(device)
        
        print(f"✓ Model created")
        
        # Dummy inputs
        image = torch.randn(batch_size, 3, 224, 224)
        text = torch.randn(batch_size, 512, 768)
        speech = torch.randn(batch_size, 128, 1280)
        
        # Forward pass
        output = model(image, text, speech)
        
        assert 'logits' in output
        assert output['logits'].shape == (batch_size, num_symptoms)
        assert 'fused_features' in output
        assert 'modality_weights' in output
        assert output['modality_weights'].shape == (batch_size, 3)
        
        print(f"✓ Forward pass successful")
        print(f"✓ Output logits shape: {output['logits'].shape}")
        print(f"✓ Modality weights: {output['modality_weights']}")
        
        return True
    
    except Exception as e:
        print(f"✗ Classifier error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_multimodal_factory():
    """Test 5: Multimodal model factory."""
    print("\n" + "="*60)
    print("TEST 5: Multimodal Factory")
    print("="*60)
    
    try:
        device = "cpu"
        
        # Test 2-modal model
        model_2modal = MultimodalFactory.create_multimodal_classifier(
            model_name='fusion_2modal',
            device=device
        )
        print(f"✓ 2-modal model created")
        
        # Test 3-modal model
        model_3modal = MultimodalFactory.create_multimodal_classifier(
            model_name='fusion_3modal',
            device=device
        )
        print(f"✓ 3-modal model created")
        
        # Get available models
        models = MultimodalFactory.get_available_models()
        assert len(models) >= 2
        print(f"✓ Available models: {models}")
        
        return True
    
    except Exception as e:
        print(f"✗ Factory error: {str(e)}")
        return False


def test_multimodal_dataset():
    """Test 6: Multimodal dataset."""
    print("\n" + "="*60)
    print("TEST 6: Multimodal Dataset")
    print("="*60)
    
    try:
        # Create sample data
        image_data, text_emb, labels, speech_emb = create_sample_multimodal_data(
            num_samples=8,
            include_speech=True
        )
        
        print(f"✓ Created sample data")
        
        # Create dataset
        dataset = MultimodalDataset(
            image_data=image_data,
            text_embeddings=text_emb,
            labels=labels,
            speech_embeddings=speech_emb,
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Get sample
        sample = dataset[0]
        assert 'image' in sample
        assert 'text' in sample
        assert 'labels' in sample
        assert 'speech' in sample
        
        print(f"✓ Sample shapes:")
        print(f"  - Image: {sample['image'].shape}")
        print(f"  - Text: {sample['text'].shape}")
        print(f"  - Speech: {sample['speech'].shape}")
        print(f"  - Labels: {sample['labels'].shape}")
        
        return True
    
    except Exception as e:
        print(f"✗ Dataset error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_multimodal_dataloader():
    """Test 7: Multimodal dataloader."""
    print("\n" + "="*60)
    print("TEST 7: Multimodal DataLoader")
    print("="*60)
    
    try:
        # Create sample data
        image_data, text_emb, labels, speech_emb = create_sample_multimodal_data(
            num_samples=8,
            include_speech=True
        )
        
        # Create dataloader
        dataloader = MultimodalDataLoader.create_dataloader(
            image_data=image_data,
            text_embeddings=text_emb,
            labels=labels,
            speech_embeddings=speech_emb,
            batch_size=2,
            shuffle=True,
        )
        
        print(f"✓ DataLoader created")
        
        # Iterate
        for batch in dataloader:
            print(f"✓ Batch shapes:")
            print(f"  - Image: {batch['image'].shape}")
            print(f"  - Text: {batch['text'].shape}")
            print(f"  - Speech: {batch['speech'].shape}")
            print(f"  - Labels: {batch['labels'].shape}")
            break
        
        return True
    
    except Exception as e:
        print(f"✗ DataLoader error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_inference_engine():
    """Test 8: Multimodal inference engine."""
    print("\n" + "="*60)
    print("TEST 8: Multimodal Inference Engine")
    print("="*60)
    
    try:
        device = "cpu"
        
        # Create model
        model = MultimodalFactory.create_multimodal_classifier(
            model_name='fusion_3modal',
            device=device
        )
        
        # Create inference engine
        engine = MultimodalInferenceEngine(model=model, device=device)
        print(f"✓ Inference engine created")
        
        # Test inference
        image = torch.randn(1, 3, 224, 224)
        text = torch.randn(1, 512, 768)
        speech = torch.randn(1, 128, 1280)
        
        prediction = engine.predict(image, text, speech)
        
        assert 'predicted_symptoms' in prediction
        assert 'confidences' in prediction
        assert 'modality_contributions' in prediction
        
        print(f"✓ Inference successful")
        print(f"✓ Predicted symptoms (top 3): {prediction['predicted_symptoms'][:3]}")
        
        return True
    
    except Exception as e:
        print(f"✗ Inference error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_backend_endpoints():
    """Test 9: Backend multimodal endpoints."""
    print("\n" + "="*60)
    print("TEST 9: Backend Multimodal Endpoints")
    print("="*60)
    
    try:
        from backend.multimodal_endpoints import router
        
        assert router is not None
        print(f"✓ Multimodal router imported")
        
        routes = router.routes
        print(f"✓ {len(routes)} endpoints defined")
        
        for route in routes:
            print(f"  - {route.path}")
        
        return True
    
    except Exception as e:
        print(f"✗ Endpoint error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Phase 4 tests."""
    print("\n" + "="*70)
    print(" MEDIC AI — PHASE 4: MULTIMODAL FUSION TEST SUITE")
    print("="*70)
    
    tests = [
        ("Import Validation", test_import_phase4),
        ("Attention Mechanisms", test_attention_mechanisms),
        ("Feature Extractors", test_feature_extractors),
        ("Multimodal Classifier", test_multimodal_classifier),
        ("Multimodal Factory", test_multimodal_factory),
        ("Multimodal Dataset", test_multimodal_dataset),
        ("Multimodal DataLoader", test_multimodal_dataloader),
        ("Inference Engine", test_inference_engine),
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
    logging.basicConfig(level=logging.INFO)
    exit_code = main()
    sys.exit(exit_code)
