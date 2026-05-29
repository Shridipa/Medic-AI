"""
Phase 4: Multimodal Fusion Models
Combines image, NLP, and speech modalities for comprehensive medical analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# ATTENTION MECHANISMS
# ============================================================================

class MultiHeadAttention(nn.Module):
    """Multi-head attention for cross-modal fusion."""
    
    def __init__(self, hidden_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch_size, seq_len_q, hidden_dim)
            key: (batch_size, seq_len_k, hidden_dim)
            value: (batch_size, seq_len_v, hidden_dim)
            mask: Optional attention mask
        
        Returns:
            output: (batch_size, seq_len_q, hidden_dim)
            attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = query.shape[0]
        
        # Linear projections
        Q = self.query(query)  # (batch_size, seq_len_q, hidden_dim)
        K = self.key(key)      # (batch_size, seq_len_k, hidden_dim)
        V = self.value(value)  # (batch_size, seq_len_v, hidden_dim)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape back
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, -1, self.hidden_dim)
        
        # Final linear projection
        output = self.fc_out(context)
        
        return output, attention_weights


class CrossModalAttention(nn.Module):
    """Cross-modal attention for fusion between modalities."""
    
    def __init__(self, hidden_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.image_to_text_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.text_to_image_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.speech_to_image_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.speech_to_text_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # Three-way fusion projection for speech
        self.fusion_projection = nn.Linear(hidden_dim * 2, hidden_dim)
    
    def forward(self, image_feat: torch.Tensor, text_feat: torch.Tensor,
                speech_feat: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Cross-modal attention fusion.
        
        Args:
            image_feat: (batch_size, 1, hidden_dim) or (batch_size, seq_len_img, hidden_dim)
            text_feat: (batch_size, seq_len_text, hidden_dim)
            speech_feat: Optional (batch_size, seq_len_speech, hidden_dim)
        
        Returns:
            Dict with fused features and attention weights
        """
        
        # Image attention to text
        image_attended_text, img2txt_weights = self.image_to_text_attn(
            image_feat, text_feat, text_feat
        )
        
        # Text attention to image
        text_attended_image, txt2img_weights = self.text_to_image_attn(
            text_feat, image_feat, image_feat
        )
        
        # Fuse image and text
        fused_img_txt = image_feat + image_attended_text * 0.5
        fused_txt_img = text_feat + text_attended_image * 0.5
        
        # Average pooling for comparison
        fused_img_txt_pool = torch.mean(fused_img_txt, dim=1) if len(fused_img_txt.shape) > 2 else fused_img_txt.squeeze(1)
        fused_txt_img_pool = torch.mean(fused_txt_img, dim=1) if len(fused_txt_img.shape) > 2 else fused_txt_img.squeeze(1)
        
        # Gate mechanism for image-text fusion
        gate_input = torch.cat([fused_img_txt_pool, fused_txt_img_pool], dim=-1)
        gate = self.fusion_gate(gate_input)
        img_txt_fused = fused_img_txt_pool * gate + fused_txt_img_pool * (1 - gate)
        
        results = {
            'fused_features': img_txt_fused,
            'image_attended_text': image_attended_text,
            'text_attended_image': text_attended_image,
            'image_to_text_weights': img2txt_weights,
            'text_to_image_weights': txt2img_weights,
        }
        
        # Speech fusion if provided
        if speech_feat is not None:
            speech_attended_image, sp2img_weights = self.speech_to_image_attn(
                speech_feat, image_feat, image_feat
            )
            speech_attended_text, sp2txt_weights = self.speech_to_text_attn(
                speech_feat, text_feat, text_feat
            )
            
            fused_speech = speech_feat + speech_attended_image * 0.3 + speech_attended_text * 0.2
            fused_speech_pool = torch.mean(fused_speech, dim=1) if len(fused_speech.shape) > 2 else fused_speech.squeeze(1)
            
            # Three-way fusion with projection
            three_way_input = torch.cat([img_txt_fused, fused_speech_pool], dim=-1)
            fused_all = self.fusion_projection(three_way_input)
            
            results['fused_features'] = fused_all
            results['speech_attended_image'] = speech_attended_image
            results['speech_attended_text'] = speech_attended_text
            results['speech_to_image_weights'] = sp2img_weights
            results['speech_to_text_weights'] = sp2txt_weights
        
        return results


# ============================================================================
# FEATURE EXTRACTORS (from previous phases)
# ============================================================================

class ImageFeatureExtractor(nn.Module):
    """Extract features from medical images."""
    
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Simple CNN backbone for demonstration
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        self.projection = nn.Linear(128, hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract image features."""
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        features = self.projection(features)
        return features.unsqueeze(1)  # (batch_size, 1, hidden_dim)


class TextFeatureExtractor(nn.Module):
    """Extract features from clinical text (BioBERT embeddings)."""
    
    def __init__(self, hidden_dim: int = 512, seq_len: int = 512):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Assume input is already BERT embeddings (768-dim)
        self.projection = nn.Linear(768, hidden_dim)
        self.seq_len = seq_len
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract text features."""
        # x shape: (batch_size, seq_len, 768) from BioBERT
        features = self.projection(x)  # (batch_size, seq_len, hidden_dim)
        return features


class SpeechFeatureExtractor(nn.Module):
    """Extract features from speech (Whisper embeddings)."""
    
    def __init__(self, hidden_dim: int = 512, seq_len: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Assume input is Whisper embeddings (1280-dim for medium)
        self.projection = nn.Linear(1280, hidden_dim)
        self.seq_len = seq_len
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract speech features."""
        # x shape: (batch_size, seq_len, 1280) from Whisper
        features = self.projection(x)  # (batch_size, seq_len, hidden_dim)
        return features


# ============================================================================
# MULTIMODAL FUSION CLASSIFIER
# ============================================================================

class MultimodalFusionClassifier(nn.Module):
    """Multimodal classifier combining image, text, and speech."""
    
    def __init__(self, hidden_dim: int = 512, num_symptoms: int = 46, num_heads: int = 8,
                 dropout: float = 0.3, use_speech: bool = True):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_symptoms = num_symptoms
        self.use_speech = use_speech
        
        # Feature extractors
        self.image_extractor = ImageFeatureExtractor(hidden_dim)
        self.text_extractor = TextFeatureExtractor(hidden_dim)
        if use_speech:
            self.speech_extractor = SpeechFeatureExtractor(hidden_dim)
        
        # Cross-modal attention
        self.cross_modal_attn = CrossModalAttention(hidden_dim, num_heads, dropout)
        
        # Classification head (fused_features are always hidden_dim after projection)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_symptoms),
        )
        
        # Modality confidence scores (fused_features are always hidden_dim after projection)
        self.modality_weights = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3 if use_speech else 2),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, image: torch.Tensor, text: torch.Tensor,
                speech: Optional[torch.Tensor] = None) -> Dict:
        """
        Forward pass with multimodal inputs.
        
        Args:
            image: (batch_size, 3, H, W) - raw image
            text: (batch_size, seq_len, 768) - BERT embeddings
            speech: Optional (batch_size, seq_len, 1280) - Whisper embeddings
        
        Returns:
            Dict with logits, attention weights, and modality confidences
        """
        
        # Extract features
        image_feat = self.image_extractor(image)  # (batch_size, 1, hidden_dim)
        text_feat = self.text_extractor(text)      # (batch_size, seq_len, hidden_dim)
        
        speech_feat = None
        if self.use_speech and speech is not None:
            speech_feat = self.speech_extractor(speech)  # (batch_size, seq_len, hidden_dim)
        
        # Cross-modal attention
        fusion_output = self.cross_modal_attn(image_feat, text_feat, speech_feat)
        fused_features = fusion_output['fused_features']
        
        # Modality weights
        modality_weights = self.modality_weights(fused_features)
        
        # Classification
        logits = self.classifier(fused_features)  # (batch_size, num_symptoms)
        
        return {
            'logits': logits,
            'fused_features': fused_features,
            'modality_weights': modality_weights,
            'attention_weights': fusion_output,
        }


# ============================================================================
# MULTIMODAL FACTORY
# ============================================================================

class MultimodalFactory:
    """Factory for creating multimodal models."""
    
    MULTIMODAL_MODELS = {
        'fusion_2modal': {
            'class': MultimodalFusionClassifier,
            'params': {'hidden_dim': 512, 'use_speech': False},
            'description': 'Image + Text fusion'
        },
        'fusion_3modal': {
            'class': MultimodalFusionClassifier,
            'params': {'hidden_dim': 512, 'use_speech': True},
            'description': 'Image + Text + Speech fusion'
        },
    }
    
    @staticmethod
    def create_multimodal_classifier(model_name: str = 'fusion_3modal',
                                     num_symptoms: int = 46,
                                     device: str = 'cuda') -> MultimodalFusionClassifier:
        """
        Create a multimodal classifier.
        
        Args:
            model_name: Model architecture name
            num_symptoms: Number of symptom classes
            device: Device for model ('cuda' or 'cpu')
        
        Returns:
            MultimodalFusionClassifier instance
        """
        
        if model_name not in MultimodalFactory.MULTIMODAL_MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model_info = MultimodalFactory.MULTIMODAL_MODELS[model_name]
        params = model_info['params'].copy()
        params['num_symptoms'] = num_symptoms
        
        model = model_info['class'](**params)
        model = model.to(device)
        
        logger.info(f"Created {model_name}: {model_info['description']}")
        logger.info(f"Model device: {device}")
        logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
    
    @staticmethod
    def get_available_models() -> List[str]:
        """Get list of available multimodal models."""
        return list(MultimodalFactory.MULTIMODAL_MODELS.keys())


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create model
    model = MultimodalFactory.create_multimodal_classifier(
        model_name='fusion_3modal',
        num_symptoms=46,
        device='cpu'
    )
    
    # Create dummy inputs
    batch_size = 2
    image = torch.randn(batch_size, 3, 224, 224)
    text = torch.randn(batch_size, 512, 768)  # BERT embeddings
    speech = torch.randn(batch_size, 128, 1280)  # Whisper embeddings
    
    # Forward pass
    output = model(image, text, speech)
    
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Fused features shape: {output['fused_features'].shape}")
    print(f"Modality weights shape: {output['modality_weights'].shape}")
    print(f"Modality weights: {output['modality_weights']}")
