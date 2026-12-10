"""Configuration loader for models, tasks, prompts, and experiment settings."""

from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def load_yaml(name: str) -> dict[str, Any]:
    """Load a YAML config file from configs/."""
    path = CONFIGS_DIR / name
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_models_config() -> dict[str, Any]:
    return load_yaml("models.yaml")


def get_tasks_config() -> dict[str, Any]:
    return load_yaml("tasks.yaml")


def get_prompts_config() -> dict[str, Any]:
    return load_yaml("prompts.yaml")


def get_experiment_config() -> dict[str, Any]:
    return load_yaml("experiment.yaml")
