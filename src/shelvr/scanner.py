"""File scanning and analysis for shelvr."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

import pandas as pd

from shelvr.categorizer import MLEngine, categorize_by_extension
from shelvr.utils import format_size

if TYPE_CHECKING:
    from collections.abc import Callable
    from logging import Logger
    from pathlib import Path


@dataclass
class FileInfo:
    """Structured information about a scanned file."""

    name: str
    path: str
    size_mb: float
    modified: datetime
    extension: str
    category: str
    hash: str | None = None

    @property
    def size_human(self) -> str:
        """Human-readable file size."""
        return format_size(self.size_mb)


@dataclass
class ScanResult:
    """Result of a directory scan."""

    files: list[FileInfo] = field(default_factory=list)
    total_files: int = 0
    total_size_mb: float = 0.0
    errors: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert scan result to a pandas DataFrame."""
        if not self.files:
            return pd.DataFrame(
                columns=["name", "path", "size_mb", "modified", "extension", "category", "hash"]
            )
        return pd.DataFrame(
            [
                {
                    "name": f.name,
                    "path": f.path,
                    "size_mb": f.size_mb,
                    "modified": f.modified,
                    "extension": f.extension,
                    "category": f.category,
                    "hash": f.hash,
                }
                for f in self.files
            ]
        )


class FileScanner:
    """Intelligent file scanner with optional ML categorization."""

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

    def _compute_hash(self, file_path: Path) -> str | None:
        """Compute MD5 hash of first 1MB for deduplication."""
        try:
            with open(file_path, "rb") as f:
                return hashlib.md5(f.read(1024 * 1024)).hexdigest()
        except (OSError, PermissionError) as exc:
            self.logger.debug("Cannot hash %s: %s", file_path, exc)
            return None

    def scan(
        self,
        use_ml: bool = False,
        progress_callback: Callable[[float], None] | None = None,
    ) -> ScanResult:
        """Scan target directory and return structured results."""
        result = ScanResult()

        if not self.target_path.exists():
            raise FileNotFoundError(f"Target path does not exist: {self.target_path}")

        if not self.target_path.is_dir():
            raise NotADirectoryError(f"Target path is not a directory: {self.target_path}")

        try:
            files = [f for f in self.target_path.iterdir() if f.is_file()]
        except PermissionError as exc:
            raise PermissionError(f"Cannot read directory: {self.target_path}") from exc

        total = len(files) or 1
        self.logger.info("Scanning %d files in %s", total, self.target_path)

        for idx, file_path in enumerate(files):
            try:
                stat = file_path.stat()
                ext = file_path.suffix.lower()

                # Determine category
                if use_ml and self.ml_engine and self.ml_engine.is_available:
                    category = self.ml_engine.predict(str(file_path))
                else:
                    category = categorize_by_extension(ext)

                file_info = FileInfo(
                    name=file_path.name,
                    path=str(file_path),
                    size_mb=round(stat.st_size / (1024 * 1024), 2),
                    modified=datetime.fromtimestamp(stat.st_mtime),
                    extension=ext,
                    category=category.label,
                    hash=self._compute_hash(file_path) if self.enable_hashing else None,
                )
                result.files.append(file_info)
                result.total_size_mb += file_info.size_mb

            except (OSError, PermissionError) as exc:
                msg = f"Skipped {file_path.name}: {exc}"
                self.logger.warning(msg)
                result.errors.append(msg)
                continue

            if progress_callback and idx % max(1, total // 20) == 0:
                progress_callback(idx / total * 100)

        result.total_files = len(result.files)
        if progress_callback:
            progress_callback(100.0)

        self.logger.info(
            "Scan complete: %d files, %.1f MB, %d errors",
            result.total_files,
            result.total_size_mb,
            len(result.errors),
        )
        return result
