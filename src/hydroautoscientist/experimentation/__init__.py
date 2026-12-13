"""
Experimenter module - Tools for experiment execution.

This module provides tools for the ExperimenterAgent:
- Model code generation via LLM
- Model registration to neuralhydrology modelzoo
- Configuration file generation
- Training and evaluation execution
"""

from hydroautoscientist.experimentation.model_generator import ModelGenerator
from hydroautoscientist.experimentation.model_registrar import ModelRegistrar
from hydroautoscientist.experimentation.config_generator import ConfigGenerator
from hydroautoscientist.experimentation.training_runner import TrainingRunner

__all__ = [
    "ModelGenerator",
    "ModelRegistrar",
    "ConfigGenerator",
    "TrainingRunner",
]