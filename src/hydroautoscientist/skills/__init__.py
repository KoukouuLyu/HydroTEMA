"""
Skills module - Agent skill configurations.

Each agent has its own skill file containing prompts, templates, and capabilities.
"""

from hydroautoscientist.skills.loader import SkillLoader, get_skill_loader

__all__ = ["SkillLoader", "get_skill_loader"]