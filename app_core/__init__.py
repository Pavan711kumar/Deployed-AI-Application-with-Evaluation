"""CampusAssist AI core package."""

from app_core.config import AppConfig, ConfigError, load_config

__all__ = [
    "AppConfig",
    "ConfigError",
    "load_config",
]
