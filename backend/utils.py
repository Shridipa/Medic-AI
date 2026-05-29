"""
Core utilities and helpers for Medic AI pipeline.
"""

import os
import logging
import torch
import yaml
from typing import Dict, Any
from pathlib import Path

# ============================================================================
# CONFIGURATION MANAGEMENT
# ============================================================================

class ConfigManager:
    """Load and manage YAML configuration."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load YAML configuration file."""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, key: str, default=None) -> Any:
        """Get nested config value using dot notation."""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
        return value if value is not None else default
    
    def __repr__(self):
        return f"ConfigManager(path={self.config_path})"


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str, log_level=logging.INFO) -> logging.Logger:
    """Create a configured logger instance."""
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    # Console handler
    handler = logging.StreamHandler()
    handler.setLevel(log_level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    return logger


# ============================================================================
# DEVICE MANAGEMENT
# ============================================================================

class DeviceManager:
    """Manage GPU/CPU device allocation."""
    
    @staticmethod
    def get_device(device_str: str = "auto") -> torch.device:
        """Get appropriate device (GPU or CPU)."""
        if device_str == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device_str == "cuda":
            # Fallback to CPU if CUDA requested but not available
            if torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                logging.warning("CUDA requested but not available. Falling back to CPU.")
                device = torch.device("cpu")
        else:
            device = torch.device(device_str)
        
        return device
    
    @staticmethod
    def get_device_info() -> Dict[str, Any]:
        """Get device information."""
        return {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        }
    
    @staticmethod
    def set_seed(seed: int = 42):
        """Set random seeds for reproducibility."""
        import random
        import numpy as np
        
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# ============================================================================
# DIRECTORY MANAGEMENT
# ============================================================================

class DirectoryManager:
    """Manage project directories."""
    
    def __init__(self, base_path: str = "./"):
        self.base_path = Path(base_path)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Ensure all necessary directories exist."""
        directories = [
            "datasets",
            "models/checkpoints",
            "logs",
            "outputs",
            "results",
            "visualizations",
        ]
        
        for dir_path in directories:
            full_path = self.base_path / dir_path
            full_path.mkdir(parents=True, exist_ok=True)
    
    def get_path(self, path_type: str) -> Path:
        """Get full path for a directory type."""
        mapping = {
            "data": self.base_path / "datasets",
            "models": self.base_path / "models/checkpoints",
            "logs": self.base_path / "logs",
            "outputs": self.base_path / "outputs",
            "results": self.base_path / "results",
            "visualizations": self.base_path / "visualizations",
        }
        return mapping.get(path_type, self.base_path)


# ============================================================================
# GLOBALS
# ============================================================================

# Global instances
_logger = None
_config = None
_device_manager = None

def get_logger() -> logging.Logger:
    """Get or create global logger."""
    global _logger
    if _logger is None:
        _logger = setup_logger("medic_ai")
    return _logger

def get_config() -> ConfigManager:
    """Get or create global config."""
    global _config
    if _config is None:
        _config = ConfigManager("config.yaml")
    return _config

def get_device() -> torch.device:
    """Get device."""
    device_str = get_config().get("training.device", "auto")
    return DeviceManager.get_device(device_str)
