"""
Config module - Global configuration management.

Handles application settings, environment variables, and model registry.
"""

from hydroautoscientist.config.settings import Settings, get_settings
from hydroautoscientist.config.model_registry import (
    ModelRegistry,
    ModelInfo,
    get_model_registry,
    refresh_model_registry,
)

__all__ = [
    "Settings",
    "get_settings",
    "ModelRegistry",
    "ModelInfo",
    "get_model_registry",
    "refresh_model_registry",
]