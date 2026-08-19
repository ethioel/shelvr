"""File scanning engine for shelvr."""

from __future__ import annotations

import fnmatch
import hashlib
import mimetypes
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from logging import Logger

    from shelvr.categorizer import MLEngine


# ────────────────────────────────
# Data Structures
# ────────────────────────────────

@dataclass(slots=True)
class FileInfo:
    """Metadata for a single scanned file."""

    path: str
    name: str
    extension: str
    size_bytes: int
    size_human: str
    size_mb: float
    modified: datetime
    category: str
    hash: str | None = None


@dataclass
class ScanResult:
    """Aggregated result of a directory scan."""

    files: list[FileInfo] = field(default_factory=list)
    total_files: int = 0
    total_size_bytes: int = 0
    total_size_mb: float = 0.0
    errors: list[str] = field(default_factory=list)
    truncated: bool = False  # PRO FIX: flag if we hit the max_files limit

    def to_dataframe(self):
        """Convert to pandas DataFrame for export."""
        import pandas as pd

        rows = []
        for f in self.files:
            rows.append(
                {
                    "name": f.name,
                    "path": f.path,
                    "extension": f.extension,
                    "size_bytes": f.size_bytes,
                    "size_human": f.size_human,
                    "modified": f.modified,
                    "category": f.category,
                    "hash": f.hash,
                }
            )
        return pd.DataFrame(rows)


# ────────────────────────────────
# Categorization Helpers
# ────────────────────────────────

_EXTENSION_MAP: dict[str, str] = {
    ".jpg": "image", ".jpeg": "image", ".png": "image", ".gif": "image",
    ".bmp": "image", ".svg": "image", ".webp": "image", ".ico": "image",
    ".tiff": "image", ".tif": "image", ".heic": "image", ".raw": "image",
    ".pdf": "document", ".doc": "document", ".docx": "document", ".odt": "document",
    ".rtf": "document", ".tex": "document", ".txt": "document", ".md": "document",
    ".epub": "document", ".mobi": "document",
    ".xls": "spreadsheet", ".xlsx": "spreadsheet", ".csv": "spreadsheet",
    ".tsv": "spreadsheet", ".ods": "spreadsheet",
    ".ppt": "presentation", ".pptx": "presentation", ".odp": "presentation", ".key": "presentation",
    ".mp4": "video", ".avi": "video", ".mkv": "video", ".mov": "video",
    ".wmv": "video", ".flv": "video", ".webm": "video", ".m4v": "video",
    ".mpeg": "video", ".mpg": "video",
    ".mp3": "audio", ".wav": "audio", ".flac": "audio", ".aac": "audio",
    ".ogg": "audio", ".wma": "audio", ".m4a": "audio", ".opus": "audio",
    ".zip": "archive", ".rar": "archive", ".7z": "archive", ".tar": "archive",
    ".gz": "archive", ".bz2": "archive", ".xz": "archive", ".tgz": "archive", ".iso": "archive",
    ".py": "code", ".js": "code", ".ts": "code", ".jsx": "code", ".tsx": "code",
    ".html": "code", ".htm": "code", ".css": "code", ".scss": "code", ".sass": "code",
    ".less": "code", ".java": "code", ".c": "code", ".cpp": "code", ".h": "code",
    ".hpp": "code", ".cs": "code", ".go": "code", ".rs": "code", ".swift": "code",
    ".kt": "code", ".php": "code", ".rb": "code", ".sh": "code", ".bash": "code",
    ".zsh": "code", ".ps1": "code", ".sql": "code", ".json": "code", ".xml": "code",
    ".yaml": "code", ".yml": "code", ".toml": "code", ".ini": "code", ".cfg": "code",
    ".conf": "code", ".dockerfile": "code", ".makefile": "code",
    ".exe": "executable", ".msi": "executable", ".dmg": "executable",
    ".pkg": "executable", ".deb": "executable", ".rpm": "executable",
    ".appimage": "executable", ".bat": "executable", ".cmd": "executable", ".bin": "executable",
    ".ttf": "font", ".otf": "font", ".woff": "font", ".woff2": "font", ".eot": "font",
    ".obj": "3d", ".fbx": "3d", ".stl": "3d", ".blend": "3d", ".dae": "3d", ".3ds": "3d",
    ".psd": "design", ".ai": "design", ".sketch": "design", ".fig": "design", ".xd": "design",
    ".db": "database", ".sqlite": "database", ".sqlite3": "database", ".mdb": "database", ".accdb": "database",
}


def _guess_category(path: Path, ml_engine: MLEngine | None = None) -> str:
    """Categorize a file by extension, MIME type, or ML model."""
    ext = path.suffix.lower()
    if ext in _EXTENSION_MAP:
        return _EXTENSION_MAP[ext]

    mime, _ = mimetypes.guess_type(str(path))
    if mime:
        if mime.startswith("image/"): return "image"
        if mime.startswith("video/"): return "video"
        if mime.startswith("audio/"): return "audio"
        if mime.startswith("text/"): return "document"
        if mime == "application/pdf": return "document"
        if mime in ("application/zip", "application/x-rar-compressed",
                      "application/x-7z-compressed", "application/gzip",
                      "application/x-tar"): return "archive"

    if ml_engine is not None and getattr(ml_engine, "is_available", False):
        try:
            predict_fn = getattr(ml_engine, "predict_category", None) or getattr(ml_engine, "predict", None)
            if predict_fn:
                ml_cat = predict_fn(str(path))
                if ml_cat:
                    return ml_cat
        except Exception:
            pass

    return "unknown"


def _format_size(size_bytes: int) -> str:
    if size_bytes == 0:
        return "0 B"
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


# ────────────────────────────────
# Scanner
# ────────────────────────────────

class FileScanner:
    """Scan a target directory and produce categorized file metadata."""

    def __init__(
        self,
        target_path: Path,
        logger: Logger,
        ml_engine: MLEngine | None = None,
        enable_hashing: bool = False,
    ) -> None:
        self.target_path = target_path.expanduser().resolve()
        self.logger = logger
        self.ml_engine = ml_engine
        self.enable_hashing = enable_hashing

    def scan(
        self,
        use_ml: bool = False,
        progress_callback: Callable[[float], None] | None = None,
        recursive: bool = False,
        max_files: int = 5000,  # PRO FIX: hard cap to prevent UI freeze
    ) -> ScanResult:
        """Scan the target directory.

        Args:
            use_ml: Whether to use the ML engine for categorization.
            progress_callback: Called with 0.0–100.0 during scanning.
            recursive: If True, scan subdirectories recursively.
            max_files: Maximum files to collect before truncating.

        Returns:
            ScanResult containing discovered files (capped at max_files).
        """
        result = ScanResult()
        ml_engine = self.ml_engine if use_ml else None
        file_paths: list[Path] = []

        # PRO FIX: Use os.scandir() instead of pathlib.rglob() — 3-5x faster,
        # and we can bail early when we hit max_files instead of building
        # a massive list first.
        try:
            if recursive:
                for root, _dirs, files in os.walk(str(self.target_path)):
                    for name in files:
                        file_paths.append(Path(root) / name)
                        if len(file_paths) >= max_files:
                            result.truncated = True
                            break
                    if len(file_paths) >= max_files:
                        break
            else:
                with os.scandir(self.target_path) as it:
                    for entry in it:
                        if entry.is_file(follow_symlinks=False):
                            file_paths.append(Path(entry.path))
                            if len(file_paths) >= max_files:
                                result.truncated = True
                                break
        except PermissionError as exc:
            raise PermissionError(f"Cannot read directory: {self.target_path}") from exc
        except OSError as exc:
            raise OSError(f"Failed to access {self.target_path}: {exc}") from exc

        total = len(file_paths)
        if total == 0:
            return result

        for idx, path in enumerate(file_paths):
            try:
                stat = path.stat()
                size_bytes = stat.st_size
                modified = datetime.fromtimestamp(stat.st_mtime)
                ext = path.suffix.lower()
                category = _guess_category(path, ml_engine=ml_engine)

                file_hash: str | None = None
                if self.enable_hashing:
                    file_hash = self._compute_hash(path)

                info = FileInfo(
                    path=str(path),
                    name=path.name,
                    extension=ext,
                    size_bytes=size_bytes,
                    size_human=_format_size(size_bytes),
                    size_mb=round(size_bytes / (1024 * 1024), 2),
                    modified=modified,
                    category=category,
                    hash=file_hash,
                )
                result.files.append(info)
                result.total_size_bytes += size_bytes

            except (OSError, PermissionError) as exc:
                msg = f"Skipped {path}: {exc}"
                self.logger.warning(msg)
                result.errors.append(msg)

            if progress_callback and total > 0:
                progress_callback((idx + 1) / total * 100)

        result.total_files = len(result.files)
        result.total_size_mb = round(result.total_size_bytes / (1024 * 1024), 2)

        if progress_callback:
            progress_callback(100.0)

        return result

    def _compute_hash(self, path: Path, max_bytes: int = 1024 * 1024) -> str | None:
        try:
            hasher = hashlib.md5()
            with open(path, "rb") as fh:
                chunk = fh.read(max_bytes)
                hasher.update(chunk)
            return hasher.hexdigest()
        except Exception as exc:
            self.logger.warning("Hashing failed for %s: %s", path, exc)
            return None
