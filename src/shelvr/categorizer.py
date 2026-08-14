"""File categorization logic for shelvr."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from logging import Logger


class Category(Enum):
    """File category enumeration."""

    CODE = ("code", "💻 Code")
    DOCUMENT = ("document", "📄 Docs")
    IMAGE = ("image", "📸 Image")
    VIDEO = ("video", "🎬 Video")
    AUDIO = ("audio", "🎵 Audio")
    ARCHIVE = ("archive", "📦 Archive")
    LOG = ("log", "📜 Logs")
    CONFIG = ("config", "⚙️ Config")
    EXECUTABLE = ("executable", "⚡ Executable")
    SPREADSHEET = ("spreadsheet", "📊 Spreadsheet")
    PRESENTATION = ("presentation", "📽️ Presentation")
    EBOOK = ("ebook", "📚 Ebook")
    OTHER = ("other", "📁 Other")

    def __init__(self, key: str, label: str) -> None:
        self.key = key
        self.label = label


# Extension-to-category mapping
EXT_MAP: dict[str, Category] = {
    # Code
    ".py": Category.CODE,
    ".js": Category.CODE,
    ".ts": Category.CODE,
    ".html": Category.CODE,
    ".css": Category.CODE,
    ".scss": Category.CODE,
    ".cpp": Category.CODE,
    ".c": Category.CODE,
    ".h": Category.CODE,
    ".java": Category.CODE,
    ".go": Category.CODE,
    ".rs": Category.CODE,
    ".rb": Category.CODE,
    ".php": Category.CODE,
    ".swift": Category.CODE,
    ".kt": Category.CODE,
    # Documents
    ".pdf": Category.DOCUMENT,
    ".docx": Category.DOCUMENT,
    ".txt": Category.DOCUMENT,
    ".md": Category.DOCUMENT,
    ".rtf": Category.DOCUMENT,
    ".odt": Category.DOCUMENT,
    # Images
    ".jpg": Category.IMAGE,
    ".jpeg": Category.IMAGE,
    ".png": Category.IMAGE,
    ".gif": Category.IMAGE,
    ".bmp": Category.IMAGE,
    ".webp": Category.IMAGE,
    ".svg": Category.IMAGE,
    ".ico": Category.IMAGE,
    ".tiff": Category.IMAGE,
    # Video
    ".mp4": Category.VIDEO,
    ".mkv": Category.VIDEO,
    ".avi": Category.VIDEO,
    ".mov": Category.VIDEO,
    ".wmv": Category.VIDEO,
    ".flv": Category.VIDEO,
    ".webm": Category.VIDEO,
    # Audio
    ".mp3": Category.AUDIO,
    ".wav": Category.AUDIO,
    ".wma": Category.AUDIO,
    ".aac": Category.AUDIO,
    ".flac": Category.AUDIO,
    ".ogg": Category.AUDIO,
    ".m4a": Category.AUDIO,
    ".opus": Category.AUDIO,
    # Archives
    ".zip": Category.ARCHIVE,
    ".rar": Category.ARCHIVE,
    ".7z": Category.ARCHIVE,
    ".tar": Category.ARCHIVE,
    ".gz": Category.ARCHIVE,
    ".bz2": Category.ARCHIVE,
    ".xz": Category.ARCHIVE,
    # Logs
    ".log": Category.LOG,
    ".out": Category.LOG,
    ".err": Category.LOG,
    # Config
    ".json": Category.CONFIG,
    ".yaml": Category.CONFIG,
    ".yml": Category.CONFIG,
    ".xml": Category.CONFIG,
    ".ini": Category.CONFIG,
    ".toml": Category.CONFIG,
    ".conf": Category.CONFIG,
    ".cfg": Category.CONFIG,
    # Executables
    ".exe": Category.EXECUTABLE,
    ".msi": Category.EXECUTABLE,
    ".dmg": Category.EXECUTABLE,
    ".sh": Category.EXECUTABLE,
    ".bat": Category.EXECUTABLE,
    ".cmd": Category.EXECUTABLE,
    ".bin": Category.EXECUTABLE,
    ".appimage": Category.EXECUTABLE,
    # Spreadsheets
    ".xls": Category.SPREADSHEET,
    ".xlsx": Category.SPREADSHEET,
    ".ods": Category.SPREADSHEET,
    ".csv": Category.SPREADSHEET,
    ".tsv": Category.SPREADSHEET,
    # Presentations
    ".ppt": Category.PRESENTATION,
    ".pptx": Category.PRESENTATION,
    ".odp": Category.PRESENTATION,
    ".key": Category.PRESENTATION,
    # Ebooks
    ".epub": Category.EBOOK,
    ".mobi": Category.EBOOK,
    ".azw": Category.EBOOK,
    ".azw3": Category.EBOOK,
}


def categorize_by_extension(ext: str) -> Category:
    """Categorize a file based on its extension."""
    return EXT_MAP.get(ext.lower(), Category.OTHER)


@dataclass
class MLEngine:
    """Wrapper for the ML inference engine."""
    def predict_with_confidence(self, file_path: str) -> tuple[Category, float]:
        """Predict category with confidence score using predict_proba."""
        if self._engine is None:
            cat = categorize_by_extension(Path(file_path).suffix)
            return cat, 1.0
        
        try:
            # Access underlying sklearn model for probabilities
            if hasattr(self._engine, 'model') and hasattr(self._engine.model, 'predict_proba'):
                import numpy as np
                x_pruned = self._engine._extract_features_from_path(file_path)
                x_scaled = self._engine.scaler.transform(x_pruned)
                cluster = self._engine.kmeans.predict(x_scaled)
                x_final = np.column_stack((x_scaled, cluster))
                probs = self._engine.model.predict_proba(x_final)[0]
                confidence = float(probs.max())
                pred = self._engine.model.predict(x_final)[0]
                pred_str = str(self._engine.le.inverse_transform([pred])[0])
            else:
                pred_str = self._engine.predict(file_path)
                confidence = 1.0
            
            for cat in Category:
                if cat.key == pred_str:
                    return cat, confidence
            return Category.OTHER, confidence
        except Exception as exc:
            self.logger.debug("ML prediction failed: %s", exc)
            cat = categorize_by_extension(Path(file_path).suffix)
            return cat, 0.5
    model_path: Path
    logger: Logger
    _engine: Any | None = None

    def __post_init__(self) -> None:
        """Lazy-load the inference engine."""
        if not self.model_path.exists():
            self.logger.warning("ML model not found at %s", self.model_path)
            return
        try:
            # Import obfuscated engine dynamically
            import sys

            core_path = Path(__file__).parent / "core"
            if core_path.exists() and str(core_path) not in sys.path:
                sys.path.insert(0, str(core_path))
            from shelvr_inference import ShelvrEngine  # type: ignore[import-not-found]

            self._engine = ShelvrEngine(model_path=str(self.model_path))
            self.logger.info("ML engine loaded successfully")
        except Exception as exc:
            self.logger.warning("Failed to load ML engine: %s", exc)

    @property
    def is_available(self) -> bool:
        """Check if the ML engine is ready."""
        return self._engine is not None

    def predict(self, file_path: str) -> Category:
        """Predict category using ML, fallback to extension-based."""
        if self._engine is None:
            return categorize_by_extension(Path(file_path).suffix)
        try:
            pred = self._engine.predict(file_path)
            for cat in Category:
                if cat.key == pred:
                    return cat
            return Category.OTHER
        except Exception as exc:
            self.logger.debug("ML prediction failed for %s: %s", file_path, exc)
            return categorize_by_extension(Path(file_path).suffix)
