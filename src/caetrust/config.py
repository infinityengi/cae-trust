"""Hydra config loader."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load(overrides: list[str] | None = None, config_name: str = "config") -> DictConfig:
    """Compose a root config (default `config`) with optional Hydra overrides."""
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return hydra.compose(config_name, overrides=overrides or [])
