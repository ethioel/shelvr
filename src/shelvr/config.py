"""Configuration management for shelvr."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_dir


@dataclass(frozen=True, slots=True)
class Config:
    """Application configuration."""

    target_path: Path
    models_dir: Path
    enable_hashing: bool
    safe_mode_default: bool
    github_release_url: str
    kaggle_dataset: str
    log_level: str

    @classmethod
    def from_env(cls) -> Config:
        """Load configuration from environment variables and defaults."""
        data_dir = Path(user_data_dir("shelvr", "SamuelK"))
        models_dir = data_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        return cls(
            target_path=Path(os.getenv("SHELVR_PATH", str(Path.home() / "Downloads"))).expanduser(),
            models_dir=models_dir,
            enable_hashing=os.getenv("SHELVR_HASHING", "false").lower() == "true",
            safe_mode_default=os.getenv("SHELVR_SAFE_MODE", "true").lower() == "true",
            github_release_url=os.getenv(
                "SHELVR_RELEASE_URL",
                "https://github.com/ethioel/shelvr/releases/download/v2.0",
            ),
            kaggle_dataset=os.getenv(
                "SHELVR_KAGGLE_DATASET",
                "ethioel/shelvr-ensemble-model",
            ),
            log_level=os.getenv("SHELVR_LOG_LEVEL", "INFO").upper(),
        )
