"""
Skill Loader - Loads agent skill configurations from YAML files.

Each agent's prompts, templates, and capabilities are stored in separate YAML files
for easy modification and management.
"""

from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field
from ruamel.yaml import YAML

from hydroautoscientist.config.settings import get_settings


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override values into a base dict."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class SkillConfig(BaseModel):
    """Configuration for an agent's skill."""

    name: str = Field(description="Skill name")
    description: str = Field(description="Skill description")
    version: str = Field(default="1.0", description="Skill version")

    # System prompt for the agent
    system_prompt: str = Field(
        default="",
        description="System prompt for LLM interactions"
    )

    # Task-specific prompts (key: task_type, value: prompt template)
    task_prompts: Dict[str, str] = Field(
        default_factory=dict,
        description="Task-specific prompt templates"
    )

    # Additional configuration
    config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional skill configuration"
    )

    def get_prompt(self, prompt_name: str, **kwargs) -> str:
        """
        Get a formatted prompt for a specific task type.

        Parameters
        ----------
        prompt_name : str
            Type of task (e.g., 'design_architecture', 'analyze_task')
        **kwargs
            Variables to substitute in the prompt template.

        Returns
        -------
        str
            Formatted prompt string.
        """
        template = self.task_prompts.get(prompt_name, "")
        if not template:
            return ""

        # Replace only declared placeholders so JSON/code braces inside the template
        # do not break formatting for the whole prompt.
        prompt = template
        for key, value in kwargs.items():
            prompt = prompt.replace(f"{{{key}}}", str(value))
        return prompt


class SkillLoader:
    """
    Loader for agent skill configurations.

    Skills are stored as YAML files in the skills directory.
    Each file contains prompts, templates, and configuration for an agent.
    """

    def __init__(self, skills_dir: Optional[Path] = None):
        """
        Initialize skill loader.

        Parameters
        ----------
        skills_dir : Optional[Path]
            Directory containing skill YAML files.
            Defaults to the skills directory in this package.
        """
        if skills_dir:
            self._skills_dir = skills_dir
        else:
            # Default to skills directory in this package
            self._skills_dir = Path(__file__).parent

        self._yaml = YAML()
        self._yaml.preserve_quotes = True

        # Cache loaded skills
        self._skills: Dict[str, SkillConfig] = {}

    def load_skill(self, agent_name: str) -> SkillConfig:
        """
        Load skill configuration for an agent.

        Parameters
        ----------
        agent_name : str
            Name of the agent (e.g., 'navigator', 'planner').

        Returns
        -------
        SkillConfig
            Loaded skill configuration.

        Raises
        ------
        FileNotFoundError
            If skill file doesn't exist.
        """
        # Check cache first
        if agent_name in self._skills:
            return self._skills[agent_name]

        # Load from YAML file
        skill_file = self._skills_dir / f"{agent_name}.yaml"
        if not skill_file.exists():
            raise FileNotFoundError(f"Skill file not found: {skill_file}")

        with open(skill_file, encoding="utf-8") as f:
            data = self._yaml.load(f)

        centralized_overrides = get_settings().get_agent_config(agent_name)
        merged_config = _deep_merge(data.get("config", {}), centralized_overrides)

        # Parse into SkillConfig
        skill = SkillConfig(
            name=data.get("name", agent_name),
            description=data.get("description", ""),
            version=data.get("version", "1.0"),
            system_prompt=data.get("system_prompt", ""),
            task_prompts=data.get("task_prompts", {}),
            config=merged_config,
        )

        # Cache it
        self._skills[agent_name] = skill
        return skill

    def get_system_prompt(self, agent_name: str) -> str:
        """
        Get system prompt for an agent.

        Parameters
        ----------
        agent_name : str
            Name of the agent.

        Returns
        -------
        str
            System prompt string.
        """
        skill = self.load_skill(agent_name)
        return skill.system_prompt

    def get_task_prompt(
        self,
        agent_name: str,
        task_type: str,
        **kwargs
    ) -> str:
        """
        Get formatted task prompt for an agent.

        Parameters
        ----------
        agent_name : str
            Name of the agent.
        task_type : str
            Type of task.
        **kwargs
            Template variables.

        Returns
        -------
        str
            Formatted prompt.
        """
        skill = self.load_skill(agent_name)
        return skill.get_prompt(task_type, **kwargs)

    def reload_skill(self, agent_name: str) -> SkillConfig:
        """
        Reload skill from file (bypass cache).

        Parameters
        ----------
        agent_name : str
            Name of the agent.

        Returns
        -------
        SkillConfig
            Reloaded skill configuration.
        """
        # Remove from cache
        if agent_name in self._skills:
            del self._skills[agent_name]

        return self.load_skill(agent_name)

    def list_skills(self) -> list:
        """
        List all available skill files.

        Returns
        -------
        list
            List of skill names (without .yaml extension).
        """
        skills = []
        for f in self._skills_dir.glob("*.yaml"):
            skills.append(f.stem)
        return skills


# Global skill loader instance
_skill_loader: Optional[SkillLoader] = None


def get_skill_loader(skills_dir: Optional[Path] = None) -> SkillLoader:
    """
    Get or create the global skill loader.

    Parameters
    ----------
    skills_dir : Optional[Path]
        Optional custom skills directory.

    Returns
    -------
    SkillLoader
        Global skill loader instance.
    """
    global _skill_loader
    if _skill_loader is None or skills_dir:
        _skill_loader = SkillLoader(skills_dir)
    return _skill_loader
