"""Model downloading from GitHub/Kaggle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from logging import Logger

REQUIRED_MODELS = [
    "shelvr_stacker.joblib",
    "shelvr_scaler.joblib",
    "shelvr_kmeans.joblib",
    "shelvr_label_encoder.joblib",
    "selected_feature_indices.npy",
]


class ModelDownloader:
    """Download ML models from GitHub Releases or Kaggle."""

    def __init__(
        self,
        base_url: str,
        models_dir: Path,
        logger: Logger,
        kaggle_dataset: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.models_dir = models_dir
        self.logger = logger
        self.kaggle_dataset = kaggle_dataset
        self.timeout = timeout

    def _download_from_github(self, filename: str) -> Path | None:
        """Download a single model file from GitHub Releases."""
        url = f"{self.base_url}/{filename}"
        dest = self.models_dir / filename

        if dest.exists():
            return dest

        try:
            with httpx.stream("GET", url, timeout=self.timeout, follow_redirects=True) as response:
                response.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=8192):
                        f.write(chunk)
            self.logger.info("Downloaded %s from GitHub", filename)
            return dest
        except Exception as exc:
            self.logger.warning("GitHub download failed for %s: %s", filename, exc)
            if dest.exists():
                dest.unlink()
            return None

    def _download_from_kaggle(self) -> bool:
        """Download all models from Kaggle dataset."""
        try:
            import shutil

            import kagglehub
        except ImportError:
            self.logger.error("kagglehub not installed. Run: pip install kagglehub")
            return False

        if not self.kaggle_dataset:
            self.logger.error("No Kaggle dataset configured")
            return False

        try:
            self.logger.info("Downloading from Kaggle dataset: %s", self.kaggle_dataset)
            dataset_path = kagglehub.dataset_download(self.kaggle_dataset)
            src_path = Path(dataset_path)

            success = True
            for filename in REQUIRED_MODELS:
                src_file = src_path / filename
                dest_file = self.models_dir / filename
                if src_file.exists():
                    shutil.copy(str(src_file), dest_file)
                    self.logger.info("Copied %s from Kaggle", filename)
                else:
                    self.logger.warning("%s not found in Kaggle dataset", filename)
                    success = False
            return success
        except Exception as exc:
            self.logger.error("Kaggle download failed: %s", exc)
            return False

    def ensure_models(self, prefer_kaggle: bool = False) -> bool:
        """Download all required models."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        missing = [f for f in REQUIRED_MODELS if not (self.models_dir / f).exists()]

        if not missing:
            return True

        if prefer_kaggle:
            if self._download_from_kaggle():
                return True
            self.logger.info("Falling back to GitHub Releases...")

        success = True
        for filename in missing:
            if self._download_from_github(filename) is None:
                success = False

        return success

    def check_models(self) -> list[str]:
        """Return list of missing model filenames."""
        return [f for f in REQUIRED_MODELS if not (self.models_dir / f).exists()]
