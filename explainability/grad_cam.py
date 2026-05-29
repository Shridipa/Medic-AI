"""
Explainability module using Grad-CAM for medical image interpretation.
Generates visual attention maps highlighting regions contributing to predictions.
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# GRAD-CAM EXPLAINABILITY
# ============================================================================

class GradCAM:
    """Gradient-based Class Activation Mapping for model interpretability."""
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: str,
        device: torch.device,
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model
            target_layer: Name of layer to visualize
            device: Device (CPU/GPU)
        """
        self.model = model
        self.device = device
        self.target_layer = target_layer
        
        # Register hooks
        self.activations = None
        self.gradients = None
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        target = self._get_target_layer()
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        target.register_forward_hook(forward_hook)
        target.register_backward_hook(backward_hook)
    
    def _get_target_layer(self) -> nn.Module:
        """Get target layer by name."""
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                return module
        raise ValueError(f"Layer '{self.target_layer}' not found")
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate Class Activation Map.
        
        Args:
            input_tensor: Input image tensor (1, 3, H, W)
            target_class: Target class index (if None, use predicted class)
        
        Returns:
            CAM heatmap (H, W)
        """
        self.model.eval()
        
        # Forward pass
        with torch.enable_grad():
            input_tensor.requires_grad = True
            outputs = self.model(input_tensor)
            
            # Get target class
            if target_class is None:
                target_class = torch.argmax(outputs, dim=1).item()
            
            # Backward pass
            self.model.zero_grad()
            score = outputs[0, target_class]
            score.backward()
        
        # Compute CAM
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # Average pooling
        cam = (weights * self.activations).sum(dim=1)[0].cpu().numpy()
        
        # Normalize
        cam = np.maximum(cam, 0)  # ReLU
        cam = cam / (cam.max() + 1e-8)  # Normalize to [0, 1]
        
        # Resize to input size
        input_size = input_tensor.shape[-1]
        cam = cv2.resize(cam, (input_size, input_size))
        
        return cam
    
    @staticmethod
    def overlay_cam_on_image(
        image: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.4,
        colormap: str = "jet",
    ) -> np.ndarray:
        """
        Overlay CAM heatmap on original image.
        
        Args:
            image: Original image (H, W, 3), normalized to [0, 1]
            cam: CAM heatmap (H, W)
            alpha: Overlay opacity
            colormap: Matplotlib colormap name
        
        Returns:
            Image with overlaid CAM (H, W, 3)
        """
        # Convert image to 0-255 range if needed
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        # Ensure image is RGB (H, W, 3)
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        
        # Resize CAM to match image size
        img_h, img_w = image.shape[:2]
        cam_resized = cv2.resize(cam, (img_w, img_h))
        
        # Apply colormap to CAM
        cam_colored = plt.get_cmap(colormap)(cam_resized)[:, :, :3]
        cam_colored = (cam_colored * 255).astype(np.uint8)
        
        # Overlay
        result = cv2.addWeighted(image, 1 - alpha, cam_colored, alpha, 0)
        
        return result


# ============================================================================
# SALIENCY MAPS
# ============================================================================

class SaliencyMap:
    """Generate saliency maps showing pixel importance."""
    
    @staticmethod
    def compute_saliency(
        model: nn.Module,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        device: torch.device = torch.device("cpu"),
    ) -> np.ndarray:
        """
        Compute saliency map using gradient magnitudes.
        
        Args:
            model: PyTorch model
            input_tensor: Input image (1, 3, H, W)
            target_class: Target class (if None, use predicted)
            device: Device
        
        Returns:
            Saliency map (H, W)
        """
        model.eval()
        input_tensor = input_tensor.to(device)
        input_tensor.requires_grad = True
        
        outputs = model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(outputs, dim=1).item()
        
        score = outputs[0, target_class]
        model.zero_grad()
        score.backward()
        
        # Get gradient magnitude
        saliency = input_tensor.grad.data.abs().max(dim=1)[0]
        saliency = saliency[0].cpu().numpy()
        
        # Normalize
        saliency = saliency / (saliency.max() + 1e-8)
        
        return saliency


# ============================================================================
# ATTENTION VISUALIZATION
# ============================================================================

class AttentionVisualizer:
    """Visualize model attention patterns."""
    
    @staticmethod
    def visualize_predictions(
        image: np.ndarray,
        prediction: str,
        confidence: float,
        cam: Optional[np.ndarray] = None,
        output_path: Optional[str] = None,
    ):
        """
        Create visualization with prediction and attention.
        
        Args:
            image: Original image
            prediction: Predicted class name
            confidence: Confidence score
            cam: Grad-CAM heatmap
            output_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 3 if cam is not None else 1, figsize=(15, 5))
        
        if cam is None:
            axes = [axes]
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title("Original X-ray")
        axes[0].axis("off")
        
        # Grad-CAM
        if cam is not None:
            axes[1].imshow(image)
            axes[1].imshow(cam, cmap="jet", alpha=0.4)
            axes[1].set_title("Grad-CAM Heatmap")
            axes[1].axis("off")
            
            # Overlay
            axes[2].imshow(GradCAM.overlay_cam_on_image(image, cam))
            axes[2].set_title("Attention Overlay")
            axes[2].axis("off")
        
        # Title with prediction
        fig.suptitle(
            f"Prediction: {prediction} ({confidence:.1%})",
            fontsize=14,
            fontweight="bold"
        )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Visualization saved: {output_path}")
        
        return fig
