"""
Model architectures for Phase 1: Medical Image Classification.
Includes ResNet50, EfficientNet, and Vision Transformer.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# BASE MODEL CLASS
# ============================================================================

class MedicalImageClassifier(nn.Module):
    """Base class for medical image classifiers."""
    
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        raise NotImplementedError
    
    def get_model_info(self) -> Dict:
        """Get model information and parameters."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": self.__class__.__name__,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "num_classes": self.num_classes,
        }


# ============================================================================
# RESNET50 — BASELINE CNN
# ============================================================================

class ResNet50Classifier(MedicalImageClassifier):
    """ResNet50 for medical image classification."""
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__(num_classes)
        
        from torchvision.models import resnet50
        
        # Load pretrained ResNet50
        self.backbone = resnet50(pretrained=pretrained)
        
        # Replace final classification layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
        
        logger.info(f"Created ResNet50 classifier with {num_classes} classes")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ============================================================================
# EFFICIENTNET — EFFICIENT ARCHITECTURE
# ============================================================================

class EfficientNetClassifier(MedicalImageClassifier):
    """EfficientNetB4 for medical image classification."""
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__(num_classes)
        
        from torchvision.models import efficientnet_b4
        
        # Load pretrained EfficientNetB4
        self.backbone = efficientnet_b4(pretrained=pretrained)
        
        # Replace final classification layer
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        
        logger.info(f"Created EfficientNetB4 classifier with {num_classes} classes")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ============================================================================
# VISION TRANSFORMER — STATE-OF-THE-ART
# ============================================================================

class ViTClassifier(MedicalImageClassifier):
    """Vision Transformer for medical image classification."""
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__(num_classes)
        
        from torchvision.models import vit_b_16
        
        # Load pretrained ViT-Base
        self.backbone = vit_b_16(pretrained=pretrained)
        
        # Replace classification head
        in_features = self.backbone.heads.head.in_features
        self.backbone.heads.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
        
        logger.info(f"Created ViT-Base classifier with {num_classes} classes")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ============================================================================
# MODEL FACTORY
# ============================================================================

class ModelFactory:
    """Factory for creating model instances."""
    
    _MODELS = {
        "resnet50": ResNet50Classifier,
        "efficientnet": EfficientNetClassifier,
        "vit": ViTClassifier,
    }
    
    @classmethod
    def create_model(
        cls,
        model_name: str,
        num_classes: int = 2,
        pretrained: bool = True,
        device: Optional[torch.device] = None
    ) -> MedicalImageClassifier:
        """
        Create a model instance.
        
        Args:
            model_name: Model name ("resnet50", "efficientnet", "vit")
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            device: Device to load model on
        
        Returns:
            Model instance
        """
        if model_name not in cls._MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model_class = cls._MODELS[model_name]
        model = model_class(num_classes=num_classes, pretrained=pretrained)
        
        if device:
            model = model.to(device)
        
        logger.info(f"Created {model_name} model: {model.get_model_info()}")
        return model
    
    @classmethod
    def get_available_models(cls) -> list:
        """Get list of available models."""
        return list(cls._MODELS.keys())


# ============================================================================
# MODEL UTILITIES
# ============================================================================

def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }


def freeze_backbone(model: nn.Module):
    """Freeze all layers except classification head."""
    # This is model-specific and should be customized
    logger.info("Freezing model backbone")
    for name, param in model.named_parameters():
        if "classifier" not in name and "head" not in name:
            param.requires_grad = False


def unfreeze_backbone(model: nn.Module):
    """Unfreeze all layers."""
    logger.info("Unfreezing model backbone")
    for param in model.parameters():
        param.requires_grad = True
