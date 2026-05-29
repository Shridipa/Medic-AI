"""
Phase 2 validation and testing script.
Tests all NLP infrastructure without requiring training.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import logging
from backend.utils import setup_logger, get_device

logger = setup_logger(__name__)

def test_imports():
    """Test all Phase 2 imports."""
    logger.info("=" * 60)
    logger.info("TESTING PHASE 2 IMPORTS")
    logger.info("=" * 60)
    
    try:
        from models.nlp_models.clinical_models import (
            SymptomClassifier,
            MedicalEntityExtractor,
            DiseaseCorrelationModel,
            CLINICALModelFactory,
            SymptomVocabulary,
            CLINICAL_MODELS,
        )
        logger.info("✓ clinical_models imports successful")
        
        from datasets.clinical_text.data_loader import (
            SymptomDataset,
            ClinicalNotesDataset,
            MedicalNERDataset,
            ClinicalDataLoaderFactory,
            create_sample_symptom_data,
        )
        logger.info("✓ data_loader imports successful")
        
        from training.nlp.trainer import (
            SymptomClassificationTrainer,
            CLINICALInferenceEngine,
        )
        logger.info("✓ trainer imports successful")
        
        from backend.nlp_endpoints import router
        logger.info("✓ nlp_endpoints imports successful")
        
        logger.info("\n✓ ALL IMPORTS SUCCESSFUL\n")
        return True
    
    except ImportError as e:
        logger.error(f"✗ Import failed: {str(e)}")
        return False


def test_vocabulary():
    """Test symptom vocabulary."""
    logger.info("=" * 60)
    logger.info("TESTING SYMPTOM VOCABULARY")
    logger.info("=" * 60)
    
    try:
        from models.nlp_models.clinical_models import SymptomVocabulary
        
        vocab = SymptomVocabulary()
        
        logger.info(f"Symptoms: {vocab.num_symptoms}")
        logger.info(f"Sample symptoms: {vocab.SYMPTOM_LIST[:5]}")
        
        logger.info(f"Diseases: {vocab.num_diseases}")
        logger.info(f"Sample diseases: {vocab.DISEASE_LIST[:5]}")
        
        # Test mappings
        fever_idx = vocab.symptom_to_idx.get("fever")
        logger.info(f"'fever' maps to index: {fever_idx}")
        
        pneumonia_idx = vocab.disease_to_idx.get("pneumonia")
        logger.info(f"'pneumonia' maps to index: {pneumonia_idx}")
        
        logger.info("\n✓ VOCABULARY TEST PASSED\n")
        return True
    
    except Exception as e:
        logger.error(f"✗ Vocabulary test failed: {str(e)}")
        return False


def test_sample_data():
    """Test sample data generation."""
    logger.info("=" * 60)
    logger.info("TESTING SAMPLE DATA GENERATION")
    logger.info("=" * 60)
    
    try:
        from datasets.clinical_text.data_loader import create_sample_symptom_data
        
        texts, labels = create_sample_symptom_data()
        
        logger.info(f"Generated {len(texts)} sample texts")
        logger.info(f"Generated {len(labels)} label sets")
        
        logger.info("\nSample texts:")
        for i, text in enumerate(texts[:3]):
            logger.info(f"  {i+1}. {text}")
        
        logger.info("\nSample labels:")
        for i, label in enumerate(labels[:3]):
            logger.info(f"  {i+1}. {label}")
        
        logger.info("\n✓ SAMPLE DATA TEST PASSED\n")
        return True
    
    except Exception as e:
        logger.error(f"✗ Sample data test failed: {str(e)}")
        return False


def test_model_creation():
    """Test model instantiation."""
    logger.info("=" * 60)
    logger.info("TESTING MODEL CREATION")
    logger.info("=" * 60)
    
    try:
        from models.nlp_models.clinical_models import CLINICALModelFactory, SymptomVocabulary
        
        device = get_device()
        vocab = SymptomVocabulary()
        
        # Try creating models
        models_to_test = ["biobert"]  # Test distilbert for speed
        
        for model_name in models_to_test:
            logger.info(f"\nCreating {model_name}...")
            
            model = CLINICALModelFactory.create_symptom_classifier(
                model_name=model_name,
                num_symptoms=vocab.num_symptoms,
                device=device,
            )
            
            logger.info(f"✓ {model_name} created successfully")
            logger.info(f"  Model info: {model.get_model_info()}")
            
            # Test forward pass
            batch_size = 2
            seq_length = 128
            
            input_ids = torch.randint(0, 1000, (batch_size, seq_length)).to(device)
            attention_mask = torch.ones(batch_size, seq_length).to(device)
            
            with torch.no_grad():
                logits, embeddings = model(input_ids, attention_mask)
            
            logger.info(f"  Output shapes: logits={logits.shape}, embeddings={embeddings.shape}")
        
        logger.info("\n✓ MODEL CREATION TEST PASSED\n")
        return True
    
    except Exception as e:
        logger.error(f"✗ Model creation test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_dataloader():
    """Test data loader creation."""
    logger.info("=" * 60)
    logger.info("TESTING DATA LOADER")
    logger.info("=" * 60)
    
    try:
        from datasets.clinical_text.data_loader import (
            ClinicalDataLoaderFactory,
            create_sample_symptom_data,
        )
        from models.nlp_models.clinical_models import CLINICAL_MODELS
        
        texts, labels = create_sample_symptom_data()
        
        # Expand labels
        from models.nlp_models.clinical_models import SymptomVocabulary
        vocab = SymptomVocabulary()
        
        full_labels = []
        for label_list in labels:
            full_label = [0] * vocab.num_symptoms
            for idx in label_list:
                if idx < len(full_label):
                    full_label[idx] = 1
            full_labels.append(full_label)
        
        # Create dataloaders
        dataloaders = ClinicalDataLoaderFactory.create_symptom_dataloaders(
            texts_train=texts[:6],
            labels_train=full_labels[:6],
            texts_val=texts[6:],
            labels_val=full_labels[6:],
            tokenizer_name=CLINICAL_MODELS["biobert"]["model_name"],
            batch_size=2,
        )
        
        logger.info(f"✓ Dataloaders created")
        
        # Test batch loading
        batch = next(iter(dataloaders["train"]))
        logger.info(f"  Train batch keys: {batch.keys()}")
        logger.info(f"  Input IDs shape: {batch['input_ids'].shape}")
        logger.info(f"  Labels shape: {batch['labels'].shape}")
        
        val_batch = next(iter(dataloaders["val"]))
        logger.info(f"  Val batch size: {val_batch['input_ids'].shape[0]}")
        
        logger.info("\n✓ DATA LOADER TEST PASSED\n")
        return True
    
    except Exception as e:
        logger.error(f"✗ Data loader test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_api_endpoints():
    """Test that API endpoints are defined."""
    logger.info("=" * 60)
    logger.info("TESTING API ENDPOINTS")
    logger.info("=" * 60)
    
    try:
        from backend.nlp_endpoints import (
            router,
            SymptomInput,
            SymptomClassificationResponse,
            EntityExtractionResponse,
            DiseaseCorrelationResponse,
        )
        
        logger.info(f"✓ NLP router loaded")
        logger.info(f"  Router prefix: {router.prefix}")
        logger.info(f"  Router tags: {router.tags}")
        
        # Count routes
        routes = [r for r in router.routes]
        logger.info(f"  Total routes: {len(routes)}")
        
        # List routes
        for route in routes:
            if hasattr(route, 'path'):
                logger.info(f"    - {route.methods} {route.path}")
        
        logger.info(f"\n✓ Pydantic models loaded:")
        logger.info(f"  - SymptomInput")
        logger.info(f"  - SymptomClassificationResponse")
        logger.info(f"  - EntityExtractionResponse")
        logger.info(f"  - DiseaseCorrelationResponse")
        
        logger.info("\n✓ API ENDPOINTS TEST PASSED\n")
        return True
    
    except Exception as e:
        logger.error(f"✗ API endpoints test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    logger.info("\n" + "=" * 60)
    logger.info("MEDIC AI — PHASE 2 VALIDATION SUITE")
    logger.info("=" * 60 + "\n")
    
    results = {
        "Imports": test_imports(),
        "Vocabulary": test_vocabulary(),
        "Sample Data": test_sample_data(),
        "Model Creation": test_model_creation(),
        "Data Loader": test_dataloader(),
        "API Endpoints": test_api_endpoints(),
    }
    
    # Summary
    logger.info("=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{test_name:.<40} {status}")
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("\n🎉 ALL TESTS PASSED - PHASE 2 READY FOR TRAINING\n")
        return 0
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed - fix issues before proceeding\n")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
