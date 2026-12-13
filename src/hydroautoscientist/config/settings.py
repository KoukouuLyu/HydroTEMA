"""
Global configuration management.

Handles application settings and environment variables.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field
from ruamel.yaml import YAML


def _get_project_root() -> Path:
    """
    Get project root directory.

    Returns the directory containing pyproject.toml (project root),
    regardless of current working directory.
    """
    # Start from this file's location
    current = Path(__file__).resolve()

    # Walk up to find pyproject.toml
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent

    # Fallback to current working directory
    return Path.cwd()


def _default_neuralhydrology_path(project_root: Optional[Path] = None) -> Path:
    """Find the sibling NeuralHydrology checkout, including from git worktrees."""
    root = project_root or _get_project_root()
    fallback = root / ".." / "neuralhydrology"
    for parent in [root.parent, *root.parents]:
        candidate = parent / "neuralhydrology"
        if (candidate / "neuralhydrology" / "modelzoo").exists():
            return candidate
    return fallback


class Settings(BaseModel):
    """
    Application settings.

    Configuration can be overridden via environment variables.
    """

    # Paths
    workspace_path: Path = Field(
        default_factory=lambda: _get_project_root() / "workspace",
        description="Path to workspace directory"
    )
    neuralhydrology_path: Optional[Path] = Field(
        default=None,
        description="Path to neuralhydrology framework"
    )
    project_config_path: Path = Field(
        default_factory=lambda: _get_project_root() / "config" / "project_config.yaml",
        description="Path to the unified project config file"
    )
    module_catalog_path: Path = Field(
        default_factory=lambda: _get_project_root() / "config" / "module_library.yaml",
        description="Path to the reusable module catalog"
    )
    project_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Loaded unified project config"
    )

    # Workspace subdirectories
    tasks_path: Path = Field(
        default=None,
        description="Path to tasks directory (workspace/tasks/)"
    )
    sessions_path: Path = Field(
        default=None,
        description="Path to sessions directory (workspace/sessions/)"
    )
    custom_models_path: Path = Field(
        default=None,
        description="Path to custom models directory (workspace/custom_models/)"
    )
    module_library_path: Path = Field(
        default=None,
        description="Path to reusable module-library assets (workspace/module_library/)"
    )
    module_library_candidates_path: Path = Field(
        default=None,
        description="Path to candidate module-library assets (workspace/module_library_candidates/)"
    )

    # LLM settings
    llm_provider: Optional[str] = Field(
        default=None,
        description="Global fallback LLM provider from config"
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="Global fallback LLM model from config"
    )
    llm_timeout: float = Field(
        default=60.0,
        description="Default LLM request timeout in seconds"
    )
    # Task settings
    max_concurrent_tasks: int = Field(
        default=3,
        description="Maximum concurrent background tasks"
    )
    default_time_scale: str = Field(
        default="daily",
        description="Default time scale for tasks"
    )

    # Data settings
    default_dataset: str = Field(
        default="camels_us",
        description="Default dataset"
    )
    default_forcings: list[str] = Field(
        default=["daymet"],
        description="Default forcing products"
    )
    data_path: Optional[Path] = Field(
        default=None,
        description="Path to CAMELS data directory"
    )
    default_basin_file: Optional[Path] = Field(
        default=None,
        description="Default basin list file path"
    )
    nh_python_executable: Optional[Path] = Field(
        default=None,
        description="Python executable used for NH subprocess training/evaluation"
    )

    def model_post_init(self, __context) -> None:
        """Initialize derived paths after model creation."""
        self._load_project_config()

        # Set workspace subdirectories
        if self.tasks_path is None:
            self.tasks_path = self.workspace_path / "tasks"
        if self.sessions_path is None:
            self.sessions_path = self.workspace_path / "sessions"
        if self.custom_models_path is None:
            self.custom_models_path = self.workspace_path / "custom_models"
        if self.module_library_path is None:
            self.module_library_path = self.workspace_path / "module_library"
        if self.module_library_candidates_path is None:
            self.module_library_candidates_path = self.workspace_path / "module_library_candidates"

        # Set data path
        if self.data_path is None:
            # Default: sibling neuralhydrology data directory
            project_root = _get_project_root()
            self.data_path = _default_neuralhydrology_path(project_root) / "data" / "CAMELS_US"

        # Set neuralhydrology path if not set
        if self.neuralhydrology_path is None:
            project_root = _get_project_root()
            self.neuralhydrology_path = _default_neuralhydrology_path(project_root)

        if self.default_basin_file is None:
            basin_value = self.get_project_config("defaults", "data", "basin_file", default="basins/10_basins.txt")
            self.default_basin_file = self.resolve_project_path(basin_value)

    def _load_project_config(self) -> None:
        """Load the unified project config file if it exists."""
        if self.project_config:
            return

        config_path = self.project_config_path
        if not config_path.exists():
            return

        yaml = YAML(typ="safe")
        with config_path.open(encoding="utf-8") as f:
            self.project_config = yaml.load(f) or {}

        self.default_dataset = str(
            self.get_project_config("defaults", "data", "dataset", default=self.default_dataset)
        )
        forcings = self.get_project_config("defaults", "data", "forcings", default=self.default_forcings)
        if isinstance(forcings, list) and forcings:
            self.default_forcings = [str(item) for item in forcings]
        self.default_time_scale = str(
            self.get_project_config("defaults", "time_scale", default=self.default_time_scale)
        )
        llm_provider = self.get_project_config(
            "llm", "fallback", "provider",
            default=self.get_project_config("llm", "provider", default=self.llm_provider),
        )
        self.llm_provider = None if llm_provider in (None, "") else str(llm_provider)
        llm_model = self.get_project_config(
            "llm", "fallback", "model",
            default=self.get_project_config("llm", "model", default=self.llm_model),
        )
        self.llm_model = None if llm_model in (None, "") else str(llm_model)
        self.llm_timeout = float(
            self.get_project_config("llm", "timeout", default=self.llm_timeout)
        )
        nh_python = self.get_project_config("environment", "nh_python_executable", default=None)
        if nh_python not in (None, ""):
            self.nh_python_executable = self.resolve_project_path(nh_python)

    def get_project_config(self, *keys: str, default: Any = None) -> Any:
        """Get a nested value from the unified project config."""
        value: Any = self.project_config
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value

    def get_agent_config(self, agent_name: str) -> Dict[str, Any]:
        """Get centralized config overrides for a specific agent."""
        value = self.get_project_config("agents", agent_name, default={})
        return value if isinstance(value, dict) else {}

    def get_llm_model_for_agent(self, agent_name: str, default: Optional[str] = None) -> str:
        """Get the preferred LLM model for a specific agent."""
        value = self.get_project_config("llm", "agents", agent_name, "model", default=None)
        if value not in (None, ""):
            return str(value)
        fallback = default if default not in (None, "") else self.llm_model
        if fallback in (None, ""):
            raise ValueError(f"No LLM model configured for agent '{agent_name}' and no global llm.fallback.model set")
        return str(fallback)

    def get_llm_provider_for_agent(self, agent_name: str, default: Optional[str] = None) -> str:
        """Get the preferred LLM provider for a specific agent."""
        value = self.get_project_config("llm", "agents", agent_name, "provider", default=None)
        if value not in (None, ""):
            return str(value)
        fallback = default if default not in (None, "") else self.llm_provider
        if fallback in (None, ""):
            raise ValueError(f"No LLM provider configured for agent '{agent_name}' and no global llm.fallback.provider set")
        return str(fallback)

    def get_llm_timeout_for_agent(self, agent_name: str, default: Optional[float] = None) -> float:
        """Get the preferred LLM timeout for a specific agent."""
        value = self.get_project_config("llm", "agents", agent_name, "timeout", default=None)
        if value not in (None, ""):
            return float(value)
        return float(default if default is not None else self.llm_timeout)

    def get_llm_base_url(self, provider: Optional[str] = None, default: Optional[str] = None) -> Optional[str]:
        """Get the configured base URL for an LLM provider."""
        provider_name = str(provider or self.llm_provider or "").strip().lower()
        if not provider_name:
            return default
        value = self.get_project_config("llm", "providers", provider_name, "base_url", default=None)
        if value not in (None, ""):
            return str(value)
        return default

    def get_llm_api_key(self, provider: Optional[str] = None, default: Optional[str] = None) -> Optional[str]:
        """Get the configured API key for an LLM provider."""
        provider_name = str(provider or self.llm_provider or "").strip().lower()
        if not provider_name:
            return default
        value = self.get_project_config("llm", "providers", provider_name, "api_key", default=None)
        if value not in (None, ""):
            return str(value)
        return default

    def resolve_project_path(self, value: Optional[Path | str]) -> Optional[Path]:
        """Resolve a project/workspace-relative path to an absolute path."""
        if value in (None, ""):
            return None

        path = value if isinstance(value, Path) else Path(str(value))
        if path.is_absolute():
            return path

        parts = list(path.parts)
        if parts and parts[0] == "workspace":
            return _get_project_root() / path
        if parts and parts[0] in {"basins", "tasks", "custom_models", "memory", "sessions", "module_library", "module_library_candidates"}:
            return self.workspace_path / path
        return _get_project_root() / path

    def ensure_workspace_dirs(self) -> None:
        """Create workspace directories if they don't exist."""
        self.workspace_path.mkdir(parents=True, exist_ok=True)
        self.tasks_path.mkdir(parents=True, exist_ok=True)
        self.sessions_path.mkdir(parents=True, exist_ok=True)
        self.custom_models_path.mkdir(parents=True, exist_ok=True)
        self.module_library_candidates_path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        """
        Create settings from environment variables.

        Returns
        -------
        Settings
            Settings populated from environment.
        """
        workspace_env = os.environ.get("HAS_WORKSPACE_PATH")
        workspace_path = Path(workspace_env) if workspace_env else _get_project_root() / "workspace"

        neuralhydrology_env = os.environ.get("NEURALHYDROLOGY_PATH")
        neuralhydrology_path = Path(neuralhydrology_env) if neuralhydrology_env else None
        project_config_env = os.environ.get("HAS_PROJECT_CONFIG_PATH")
        project_config_path = Path(project_config_env) if project_config_env else _get_project_root() / "config" / "project_config.yaml"

        llm_provider = os.environ.get("HAS_LLM_PROVIDER")
        llm_model = os.environ.get("HAS_LLM_MODEL")
        llm_timeout = float(os.environ.get("HAS_LLM_TIMEOUT", "60"))

        return cls(
            workspace_path=workspace_path,
            neuralhydrology_path=neuralhydrology_path,
            project_config_path=project_config_path,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_timeout=llm_timeout,
        )


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Returns
    -------
    Settings
        Application settings.
    """
    return Settings.from_env()
