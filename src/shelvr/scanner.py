"""Scanning engine for shelvr"""

from __future__ import annotations

import fnmatch
import hashlib
import mimetypes
import os
import stat as stat_module
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from logging import Logger

    from shelvr.categorizer import MLEngine


# ────────────────────────────────
# Data Structures
# ────────────────────────────────


@dataclass(slots=True)
class FileInfo:
    path: str
    name: str
    extension: str
    size_bytes: int
    size_human: str
    size_mb: float
    modified: datetime
    category: str
    hash: str | None = None

    # Pro metadata
    is_hidden: bool = False
    is_system: bool = False
    is_symlink: bool = False
    depth: int = 0

    # New: content-aware fields
    detected_type: str = "unknown"  # magic-byte detection result
    is_empty: bool = False
    age_days: int = 0


@dataclass
class ScanResult:
    files: list[FileInfo] = field(default_factory=list)

    total_files: int = 0
    total_size_bytes: int = 0
    total_size_mb: float = 0.0

    errors: list[str] = field(default_factory=list)
    errors_truncated: bool = False

    cancelled: bool = False
    elapsed: float = 0.0

    scanned_dirs: int = 0
    skipped_dirs: int = 0
    scanned_files: int = 0
    skipped_files: int = 0
    duplicate_groups: int = 0

    # New: category breakdown for quick stats
    category_counts: dict[str, int] = field(default_factory=dict)
    extension_counts: dict[str, int] = field(default_factory=dict)
    largest_files: list[FileInfo] = field(default_factory=list)
    newest_files: list[FileInfo] = field(default_factory=list)
    oldest_files: list[FileInfo] = field(default_factory=list)

    def to_dataframe(self):
        import pandas as pd

        rows = [
            {
                "name": f.name,
                "path": f.path,
                "extension": f.extension,
                "size_bytes": f.size_bytes,
                "size_human": f.size_human,
                "size_mb": f.size_mb,
                "modified": f.modified,
                "category": f.category,
                "hash": f.hash,
                "is_hidden": f.is_hidden,
                "is_system": f.is_system,
                "is_symlink": f.is_symlink,
                "depth": f.depth,
                "detected_type": f.detected_type,
                "is_empty": f.is_empty,
                "age_days": f.age_days,
            }
            for f in self.files
        ]
        return pd.DataFrame(rows)


@dataclass(slots=True)
class _Candidate:
    path: Path
    stat_result: os.stat_result
    is_symlink: bool
    is_hidden: bool
    is_system: bool
    depth: int


# ────────────────────────────────
# File Signature Detection
# ────────────────────────────────

# Magic byte signatures for common file types.
# Checked in order; first match wins.
_MAGIC_SIGNATURES: list[tuple[bytes, int, str]] = [
    # (magic_bytes, offset, detected_type)
    (b"\x89PNG\r\n\x1a\n", 0, "image"),
    (b"\xff\xd8\xff", 0, "image"),
    (b"GIF87a", 0, "image"),
    (b"GIF89a", 0, "image"),
    (b"RIFF", 0, "image"),  # could be webp/avi – refined below
    (b"BM", 0, "image"),
    (b"%PDF", 0, "document"),
    (b"PK\x03\x04", 0, "archive"),
    (b"PK\x05\x06", 0, "archive"),
    (b"PK\x07\x08", 0, "archive"),
    (b"\x1f\x8b", 0, "archive"),
    (b"BZh", 0, "archive"),
    (b"\xfd7zXZ\x00", 0, "archive"),
    (b"7z\xbc\xaf\x27\x1c", 0, "archive"),
    (b"Rar!\x1a\x07", 0, "archive"),
    (b"\x37\x7a\xbc\xaf", 0, "archive"),
    (b"ID3", 0, "audio"),
    (b"\xff\xfb", 0, "audio"),
    (b"\xff\xf3", 0, "audio"),
    (b"\xff\xf2", 0, "audio"),
    (b"OggS", 0, "audio"),
    (b"fLaC", 0, "audio"),
    (b"\x00\x00\x00", 0, "audio"),  # m4a/aac – refined by extension
    (b"\x1a\x45\xdf\xa3", 0, "video"),  # MKV/WebM
    (b"\x00\x00\x00\x18ftyp", 0, "video"),
    (b"\x00\x00\x00\x1cftyp", 0, "video"),
    (b"\x00\x00\x00\x20ftyp", 0, "video"),
    (b"\x30\x26\xb2\x75", 0, "video"),  # WMV/ASF
    (b"\x00\x00\x01\xba", 0, "video"),  # MPEG
    (b"\x00\x00\x01\xb3", 0, "video"),
    (b"MZ", 0, "executable"),
    (b"\x7fELF", 0, "executable"),
    (b"\xca\xfe\xba\xbe", 0, "executable"),  # Mach-O
    (b"\xcf\xfa\xed\xfe", 0, "executable"),  # Mach-O 64
    (b"SQLite format 3\x00", 0, "database"),
    (b"\x00\x01\x00\x00\x00", 0, "font"),  # TTF
    (b"OTTO", 0, "font"),  # OTF
    (b"wOFF", 0, "font"),
    (b"wOF2", 0, "font"),
]

_MAGIC_HEADER_SIZE = 16  # bytes to read for signature check


def _detect_type_by_signature(path: Path, size: int) -> str:
    """
    Read the first few bytes and match against known magic signatures.
    Returns 'unknown' if no match or file is unreadable.
    """
    if size == 0:
        return "empty"

    try:
        with open(path, "rb") as fh:
            header = fh.read(_MAGIC_HEADER_SIZE)

        if not header:
            return "empty"

        for magic, offset, detected in _MAGIC_SIGNATURES:
            end = offset + len(magic)
            if len(header) >= end and header[offset:end] == magic:
                return detected

    except (OSError, PermissionError):
        pass

    return "unknown"


# ────────────────────────────────
# Category Knowledge
# ────────────────────────────────

_SPECIAL_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".tar.gz", "archive"),
    (".tar.bz2", "archive"),
    (".tar.xz", "archive"),
    (".tar.zst", "archive"),
    (".tar.lz4", "archive"),
    (".tar.lz", "archive"),
    (".tar.lzma", "archive"),
    (".tar.z", "archive"),
)

_EXTENSION_MAP: dict[str, str] = {
    # Images
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".gif": "image",
    ".bmp": "image",
    ".svg": "image",
    ".webp": "image",
    ".ico": "image",
    ".tiff": "image",
    ".tif": "image",
    ".heic": "image",
    ".heif": "image",
    ".raw": "image",
    ".cr2": "image",
    ".nef": "image",
    ".arw": "image",
    ".dng": "image",
    ".avif": "image",
    ".jfif": "image",
    # Documents
    ".pdf": "document",
    ".doc": "document",
    ".docx": "document",
    ".odt": "document",
    ".rtf": "document",
    ".tex": "document",
    ".txt": "document",
    ".md": "document",
    ".markdown": "document",
    ".epub": "document",
    ".mobi": "document",
    ".azw": "document",
    ".azw3": "document",
    ".fb2": "document",
    ".pages": "document",
    # Spreadsheets
    ".xls": "spreadsheet",
    ".xlsx": "spreadsheet",
    ".csv": "spreadsheet",
    ".tsv": "spreadsheet",
    ".ods": "spreadsheet",
    ".numbers": "spreadsheet",
    # Presentations
    ".ppt": "presentation",
    ".pptx": "presentation",
    ".odp": "presentation",
    ".key": "presentation",
    # Video
    ".mp4": "video",
    ".avi": "video",
    ".mkv": "video",
    ".mov": "video",
    ".wmv": "video",
    ".flv": "video",
    ".webm": "video",
    ".m4v": "video",
    ".mpeg": "video",
    ".mpg": "video",
    ".3gp": "video",
    ".ts": "video",
    # Audio
    ".mp3": "audio",
    ".wav": "audio",
    ".flac": "audio",
    ".aac": "audio",
    ".ogg": "audio",
    ".wma": "audio",
    ".m4a": "audio",
    ".opus": "audio",
    ".aiff": "audio",
    ".aif": "audio",
    ".mid": "audio",
    ".midi": "audio",
    # Archives
    ".zip": "archive",
    ".rar": "archive",
    ".7z": "archive",
    ".tar": "archive",
    ".gz": "archive",
    ".bz2": "archive",
    ".xz": "archive",
    ".tgz": "archive",
    ".tbz2": "archive",
    ".txz": "archive",
    ".zst": "archive",
    ".lz": "archive",
    ".lzma": "archive",
    ".cab": "archive",
    ".iso": "archive",
    ".img": "archive",
    ".dmg": "archive",
    ".apk": "archive",
    ".xapk": "archive",
    # Code
    ".py": "code",
    ".js": "code",
    ".ts": "code",
    ".jsx": "code",
    ".tsx": "code",
    ".html": "code",
    ".htm": "code",
    ".css": "code",
    ".scss": "code",
    ".sass": "code",
    ".less": "code",
    ".java": "code",
    ".c": "code",
    ".cpp": "code",
    ".h": "code",
    ".hpp": "code",
    ".cs": "code",
    ".go": "code",
    ".rs": "code",
    ".swift": "code",
    ".kt": "code",
    ".php": "code",
    ".rb": "code",
    ".sh": "code",
    ".bash": "code",
    ".zsh": "code",
    ".ps1": "code",
    ".sql": "code",
    ".json": "code",
    ".xml": "code",
    ".yaml": "code",
    ".yml": "code",
    ".toml": "code",
    ".ini": "code",
    ".cfg": "code",
    ".conf": "code",
    ".dockerfile": "code",
    ".makefile": "code",
    ".vue": "code",
    ".svelte": "code",
    ".astro": "code",
    ".ipynb": "code",
    ".lua": "code",
    ".pl": "code",
    ".r": "code",
    ".jl": "code",
    ".dart": "code",
    ".sol": "code",
    # Executables
    ".exe": "executable",
    ".msi": "executable",
    ".pkg": "executable",
    ".deb": "executable",
    ".rpm": "executable",
    ".appimage": "executable",
    ".bat": "executable",
    ".cmd": "executable",
    ".bin": "executable",
    ".run": "executable",
    ".jar": "executable",
    ".ps1xml": "executable",
    # Fonts
    ".ttf": "font",
    ".otf": "font",
    ".woff": "font",
    ".woff2": "font",
    ".eot": "font",
    # 3D
    ".obj": "3d",
    ".fbx": "3d",
    ".stl": "3d",
    ".blend": "3d",
    ".dae": "3d",
    ".3ds": "3d",
    ".gltf": "3d",
    ".glb": "3d",
    ".usd": "3d",
    ".usda": "3d",
    ".usdz": "3d",
    # Design
    ".psd": "design",
    ".ai": "design",
    ".sketch": "design",
    ".fig": "design",
    ".xd": "design",
    ".afdesign": "design",
    ".afphoto": "design",
    ".kra": "design",
    # Databases
    ".db": "database",
    ".sqlite": "database",
    ".sqlite3": "database",
    ".mdb": "database",
    ".accdb": "database",
    ".db3": "database",
    ".s3db": "database",
}

_FILENAME_ONLY_MAP: dict[str, str] = {
    "makefile": "code",
    "dockerfile": "code",
    "rakefile": "code",
    "gemfile": "code",
    "procfile": "code",
    "cmakelists.txt": "code",
    ".gitignore": "config",
    ".gitattributes": "config",
    ".editorconfig": "config",
    "license": "document",
    "readme": "document",
    "changelog": "document",
}


def _guess_category(path: Path, ml_engine: MLEngine | None = None) -> str:
    name = path.name.lower()

    for suffix, category in _SPECIAL_SUFFIXES:
        if name.endswith(suffix):
            return category

    ext = path.suffix.lower()
    if ext in _EXTENSION_MAP:
        return _EXTENSION_MAP[ext]

    # Filename-only matches (no extension)
    if name in _FILENAME_ONLY_MAP:
        return _FILENAME_ONLY_MAP[name]

    # MIME fallback
    try:
        mime, _ = mimetypes.guess_type(str(path))
        if mime:
            if mime.startswith("image/"):
                return "image"
            if mime.startswith("video/"):
                return "video"
            if mime.startswith("audio/"):
                return "audio"
            if mime.startswith("text/"):
                return "document"
            if mime == "application/pdf":
                return "document"
            if mime in {
                "application/zip",
                "application/x-rar-compressed",
                "application/x-7z-compressed",
                "application/gzip",
                "application/x-tar",
                "application/x-bzip2",
                "application/x-xz",
                "application/zstd",
            }:
                return "archive"
    except Exception:
        pass

    # ML fallback
    if ml_engine is not None and getattr(ml_engine, "is_available", False):
        try:
            predict_fn = getattr(ml_engine, "predict_category", None) or getattr(
                ml_engine, "predict", None
            )
            if predict_fn:
                ml_cat = predict_fn(str(path))
                if ml_cat:
                    return str(ml_cat)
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


def _safe_mtime(timestamp: float) -> datetime:
    """Convert a timestamp safely, clamping to valid range."""
    try:
        return datetime.fromtimestamp(timestamp)
    except (OSError, ValueError, OverflowError):
        return datetime.now()


# ────────────────────────────────
# Scan Profile
# ────────────────────────────────

ScanProfile = Literal["quick", "standard", "deep"]

_PROFILE_DEFAULTS: dict[ScanProfile, dict] = {
    "quick": {
        "enable_hashing": False,
        "detect_signatures": False,
        "hash_workers": 1,
    },
    "standard": {
        "enable_hashing": True,
        "detect_signatures": True,
        "hash_workers": 4,
    },
    "deep": {
        "enable_hashing": True,
        "detect_signatures": True,
        "hash_workers": 8,
    },
}


# ────────────────────────────────
# Pro Scanner
# ────────────────────────────────

HashMode = Literal["none", "fast", "smart", "full"]


class FileScanner:
    """
    Professional file scanner.

    Drop-in compatible:
        FileScanner(target_path, logger, ml_engine, enable_hashing)

    New in v3:
        - Scan profiles: quick / standard / deep
        - Magic-byte file signature detection
        - Concurrent hashing via thread pool
        - Better progress estimation
        - Richer ScanResult with category/ext breakdowns
        - Top-N largest / newest / oldest file tracking
        - Incremental scan support via mtime+size cache
    """

    DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        ".tox",
        "node_modules",
        "$RECYCLE.BIN",
        "System Volume Information",
        ".Spotlight-V100",
        ".Trashes",
        ".fseventsd",
        "Recovery",
    )

    def __init__(
        self,
        target_path: Path,
        logger: Logger,
        ml_engine: MLEngine | None = None,
        enable_hashing: bool = False,
        *,
        profile: ScanProfile | None = None,
        ignore_patterns: Iterable[str] | None = None,
        extra_ignore_patterns: Iterable[str] | None = None,
        include_hidden: bool = True,
        include_system: bool = True,
        include_symlinks: bool = True,
        follow_symlinks: bool = False,
        min_file_size: int = 0,
        max_file_size: int = 0,
        max_files: int = 0,
        max_errors: int = 1000,
        hash_mode: HashMode = "smart",
        full_hash_max_bytes: int = 32 * 1024 * 1024,
        chunk_size: int = 1024 * 1024,
        hash_workers: int = 4,
        detect_signatures: bool = True,
        top_n: int = 10,
        incremental_cache: dict[str, tuple[float, int, str]] | None = None,
    ) -> None:
        self.target_path = target_path.expanduser().resolve()
        self.logger = logger
        self.ml_engine = ml_engine

        # Apply profile defaults, explicit kwargs override
        if profile is not None:
            defaults = _PROFILE_DEFAULTS.get(profile, _PROFILE_DEFAULTS["standard"])
            enable_hashing = defaults["enable_hashing"]
            detect_signatures = defaults["detect_signatures"]
            hash_workers = defaults["hash_workers"]

        self.enable_hashing = enable_hashing
        self.detect_signatures = detect_signatures
        self.hash_workers = max(1, int(hash_workers))
        self.top_n = max(1, int(top_n))

        # Ignore patterns
        base_patterns = (
            list(self.DEFAULT_IGNORE_PATTERNS) if ignore_patterns is None else list(ignore_patterns)
        )
        if extra_ignore_patterns:
            base_patterns.extend(extra_ignore_patterns)
        self.ignore_patterns = base_patterns

        self._ignore_names = {
            p.lower() for p in self.ignore_patterns if p and not any(c in p for c in "*?[/\\")
        }
        self._ignore_globs = [
            p.replace("\\", "/").lower()
            for p in self.ignore_patterns
            if p and p.lower() not in self._ignore_names
        ]

        self.include_hidden = include_hidden
        self.include_system = include_system
        self.include_symlinks = include_symlinks
        self.follow_symlinks = follow_symlinks

        self.min_file_size = max(0, int(min_file_size))
        self.max_file_size = max(0, int(max_file_size))
        self.max_files = max(0, int(max_files))
        self.max_errors = max(1, int(max_errors))

        self.hash_mode: HashMode = (
            hash_mode if hash_mode in {"none", "fast", "smart", "full"} else "smart"
        )
        self.full_hash_max_bytes = max(0, int(full_hash_max_bytes))
        self.chunk_size = max(4096, int(chunk_size))

        # Incremental scan cache: path_str → (mtime, size, category)
        self._incremental_cache = incremental_cache or {}

        self._cancel_event = threading.Event()

    # ── Public API ─────────────────────────────

    def cancel(self) -> None:
        self._cancel_event.set()

    def scan(
        self,
        use_ml: bool = False,
        progress_callback: Callable[[float], None] | None = None,
        recursive: bool = False,
        *,
        cancel_event: threading.Event | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> ScanResult:
        start = time.perf_counter()
        result = ScanResult()

        # Progress throttle
        _last_emit = [0.0]

        def emit_progress(pct: float, force: bool = False) -> None:
            if progress_callback is None:
                return
            now = time.perf_counter()
            if not force and (now - _last_emit[0]) < 0.08:
                return
            _last_emit[0] = now
            try:
                progress_callback(max(0.0, min(100.0, float(pct))))
            except Exception:
                pass

        def cancelled() -> bool:
            if self._cancel_event.is_set():
                return True
            if cancel_event is not None and cancel_event.is_set():
                return True
            if is_cancelled is not None:
                try:
                    return bool(is_cancelled())
                except Exception:
                    return False
            return False

        emit_progress(0.0, force=True)

        # Validate target
        if not self.target_path.exists():
            self._add_error(result, f"Target does not exist: {self.target_path}")
            emit_progress(100.0, force=True)
            return result

        if not self.target_path.is_dir():
            self._add_error(result, f"Target is not a directory: {self.target_path}")
            emit_progress(100.0, force=True)
            return result

        ml_engine = self.ml_engine if use_ml else None

        # ── Phase 1: Traversal (0–10%) ──────────────────────────────
        candidates = self._traverse(cancelled, emit_progress, recursive, result)

        emit_progress(10.0, force=True)

        total = len(candidates)
        if total == 0:
            result.cancelled = cancelled()
            result.elapsed = time.perf_counter() - start
            emit_progress(100.0, force=True)
            return result

        # ── Phase 2: Metadata + hashing (10–100%) ──────────────────
        self._process_candidates(
            candidates,
            result,
            ml_engine,
            cancelled,
            emit_progress,
            total,
        )

        # ── Phase 3: Post-processing ─────────────────────────────────
        self._finalize_result(result)

        result.total_files = len(result.files)
        result.total_size_mb = round(result.total_size_bytes / (1024 * 1024), 2)
        result.cancelled = cancelled()
        result.elapsed = time.perf_counter() - start

        emit_progress(100.0, force=True)
        return result

    # ── Phase 1: Traversal ────────────────────────────────────────────

    def _traverse(
        self,
        cancelled: Callable[[], bool],
        emit_progress: Callable[[float, bool], None],
        recursive: bool,
        result: ScanResult,
    ) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        stack: list[Path] = [self.target_path]
        stop = False
        dirs_seen = 0

        while stack and not stop:
            if cancelled():
                break

            current = stack.pop()

            if current != self.target_path and self._should_ignore_path(current, current.name):
                result.skipped_dirs += 1
                continue

            try:
                with os.scandir(current) as it:
                    for entry in it:
                        if cancelled():
                            stop = True
                            break

                        try:
                            cand = self._process_entry(entry, recursive, stack, result)
                            if cand is not None:
                                candidates.append(cand)
                                if self.max_files and len(candidates) >= self.max_files:
                                    self._add_error(
                                        result,
                                        f"Max file limit reached ({self.max_files}).",
                                    )
                                    stop = True
                                    break
                        except OSError as exc:
                            result.skipped_files += 1
                            self._add_error(result, f"Entry error in {current}: {exc}")

                    dirs_seen += 1
                    # Smooth progress: 0→10% over traversal
                    if dirs_seen % 50 == 0:
                        emit_progress(min(10.0, dirs_seen * 0.05), False)

            except PermissionError as exc:
                result.skipped_dirs += 1
                self._add_error(result, f"Permission denied: {current} ({exc})")
            except OSError as exc:
                result.skipped_dirs += 1
                self._add_error(result, f"Directory error: {current} ({exc})")

        return candidates

    def _process_entry(
        self,
        entry: os.DirEntry,
        recursive: bool,
        stack: list[Path],
        result: ScanResult,
    ) -> _Candidate | None:
        """Process a single DirEntry. Returns a _Candidate or None."""
        name = entry.name
        path = Path(entry.path)

        # Symlink handling
        if entry.is_symlink():
            if entry.is_dir(follow_symlinks=True):
                result.skipped_dirs += 1
                return None

            if not self.include_symlinks:
                result.skipped_files += 1
                return None

            try:
                st = entry.stat(follow_symlinks=True)
            except OSError:
                result.skipped_files += 1
                return None

            if stat_module.S_ISDIR(st.st_mode):
                result.skipped_dirs += 1
                return None

            is_symlink = True

        else:
            if entry.is_dir(follow_symlinks=False):
                result.scanned_dirs += 1
                if recursive and not self._should_ignore_path(path, name):
                    stack.append(path)
                else:
                    result.skipped_dirs += 1
                return None

            if not entry.is_file(follow_symlinks=False):
                result.skipped_files += 1
                return None

            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                result.skipped_files += 1
                return None

            is_symlink = False

        # Ignore patterns
        if self._should_ignore_path(path, name):
            result.skipped_files += 1
            return None

        # Hidden / system flags
        hidden, system = self._detect_flags(name, st)

        if not self.include_hidden and hidden:
            result.skipped_files += 1
            return None
        if not self.include_system and system:
            result.skipped_files += 1
            return None

        # Size filters
        size = int(st.st_size)
        if self.min_file_size and size < self.min_file_size:
            result.skipped_files += 1
            return None
        if self.max_file_size and size > self.max_file_size:
            result.skipped_files += 1
            return None

        return _Candidate(
            path=path,
            stat_result=st,
            is_symlink=is_symlink,
            is_hidden=hidden,
            is_system=system,
            depth=self._depth_of(path),
        )

    # ── Phase 2: Processing ───────────────────────────────────────────

    def _process_candidates(
        self,
        candidates: list[_Candidate],
        result: ScanResult,
        ml_engine: MLEngine | None,
        cancelled: Callable[[], bool],
        emit_progress: Callable[[float, bool], None],
        total: int,
    ) -> None:
        now = datetime.now()

        # If hashing is enabled and we have multiple workers, use a thread pool
        use_pool = self.enable_hashing and self.hash_mode != "none" and self.hash_workers > 1

        if use_pool:
            self._process_with_pool(
                candidates,
                result,
                ml_engine,
                cancelled,
                emit_progress,
                total,
                now,
            )
        else:
            self._process_sequential(
                candidates,
                result,
                ml_engine,
                cancelled,
                emit_progress,
                total,
                now,
            )

    def _process_sequential(
        self,
        candidates: list[_Candidate],
        result: ScanResult,
        ml_engine: MLEngine | None,
        cancelled: Callable[[], bool],
        emit_progress: Callable[[float, bool], None],
        total: int,
        now: datetime,
    ) -> None:
        for idx, cand in enumerate(candidates, start=1):
            if cancelled():
                break

            try:
                info = self._build_file_info(cand, ml_engine, cancelled, now)
                result.files.append(info)
                result.total_size_bytes += info.size_bytes
                result.scanned_files += 1
            except Exception as exc:
                result.skipped_files += 1
                self._add_error(result, f"Skipped {cand.path}: {exc}")

            pct = 10.0 + (90.0 * (idx / total))
            emit_progress(pct, False)

    def _process_with_pool(
        self,
        candidates: list[_Candidate],
        result: ScanResult,
        ml_engine: MLEngine | None,
        cancelled: Callable[[], bool],
        emit_progress: Callable[[float, bool], None],
        total: int,
        now: datetime,
    ) -> None:
        """
        Hash files concurrently while building metadata sequentially.
        Category guessing and ML calls stay on the main thread to avoid
        thread-safety issues with the ML engine.
        """
        # Pre-submit hashing tasks
        future_to_idx: dict = {}

        with ThreadPoolExecutor(max_workers=self.hash_workers) as pool:
            futures = {}
            for idx, cand in enumerate(candidates):
                if cancelled():
                    break
                if self.enable_hashing and self.hash_mode != "none":
                    size = int(cand.stat_result.st_size)
                    fut = pool.submit(self._compute_hash, cand.path, size, cancelled)
                    futures[fut] = idx

            # Process metadata while hashes compute in background
            hash_results: dict[int, str | None] = {}

            # Collect completed hashes as we go
            done_futures = set()

            for idx, cand in enumerate(candidates, start=1):
                if cancelled():
                    break

                # Check if any hash futures are done
                for fut in list(futures.keys()):
                    if fut.done() and fut not in done_futures:
                        done_futures.add(fut)
                        try:
                            hash_results[futures[fut]] = fut.result()
                        except Exception:
                            hash_results[futures[fut]] = None

                try:
                    info = self._build_file_info(
                        cand,
                        ml_engine,
                        cancelled,
                        now,
                        precomputed_hash=hash_results.get(idx - 1),
                    )
                    result.files.append(info)
                    result.total_size_bytes += info.size_bytes
                    result.scanned_files += 1
                except Exception as exc:
                    result.skipped_files += 1
                    self._add_error(result, f"Skipped {cand.path}: {exc}")

                pct = 10.0 + (90.0 * (idx / total))
                emit_progress(pct, False)

            # Wait for remaining hashes
            for fut in futures:
                if fut not in done_futures:
                    try:
                        hash_results[futures[fut]] = fut.result()
                    except Exception:
                        hash_results[futures[fut]] = None

    def _build_file_info(
        self,
        cand: _Candidate,
        ml_engine: MLEngine | None,
        cancelled: Callable[[], bool],
        now: datetime,
        precomputed_hash: str | None = None,
    ) -> FileInfo:
        path = cand.path
        st = cand.stat_result

        size_bytes = int(st.st_size)
        modified = _safe_mtime(st.st_mtime)
        ext = path.suffix.lower()

        # Incremental cache check
        path_key = str(path)
        cached = self._incremental_cache.get(path_key)
        if cached is not None:
            cached_mtime, cached_size, cached_cat = cached
            if abs(st.st_mtime - cached_mtime) < 0.001 and st.st_size == cached_size:
                category = cached_cat
            else:
                category = _guess_category(path, ml_engine=ml_engine)
                self._incremental_cache[path_key] = (st.st_mtime, st.st_size, category)
        else:
            category = _guess_category(path, ml_engine=ml_engine)
            self._incremental_cache[path_key] = (st.st_mtime, st.st_size, category)

        # Signature detection
        detected_type = "unknown"
        if self.detect_signatures:
            detected_type = _detect_type_by_signature(path, size_bytes)

        # Hashing
        file_hash: str | None = precomputed_hash
        if file_hash is None and self.enable_hashing and self.hash_mode != "none":
            file_hash = self._compute_hash(path, size_bytes, cancelled)

        age_days = max(0, (now - modified).days)

        return FileInfo(
            path=str(path),
            name=path.name,
            extension=ext,
            size_bytes=size_bytes,
            size_human=_format_size(size_bytes),
            size_mb=round(size_bytes / (1024 * 1024), 2),
            modified=modified,
            category=category,
            hash=file_hash,
            is_hidden=cand.is_hidden,
            is_system=cand.is_system,
            is_symlink=cand.is_symlink,
            depth=cand.depth,
            detected_type=detected_type,
            is_empty=(size_bytes == 0),
            age_days=age_days,
        )

    # ── Phase 3: Finalize ─────────────────────────────────────────────

    def _finalize_result(self, result: ScanResult) -> None:
        """Compute aggregate stats after all files are collected."""
        if not result.files:
            return

        cat_counts: dict[str, int] = {}
        ext_counts: dict[str, int] = {}

        for f in result.files:
            cat_counts[f.category] = cat_counts.get(f.category, 0) + 1
            ext_counts[f.extension] = ext_counts.get(f.extension, 0) + 1

        result.category_counts = dict(sorted(cat_counts.items(), key=lambda x: x[1], reverse=True))
        result.extension_counts = dict(sorted(ext_counts.items(), key=lambda x: x[1], reverse=True))

        # Top-N lists
        result.largest_files = sorted(result.files, key=lambda f: f.size_bytes, reverse=True)[
            : self.top_n
        ]

        result.newest_files = sorted(result.files, key=lambda f: f.modified, reverse=True)[
            : self.top_n
        ]

        result.oldest_files = sorted(result.files, key=lambda f: f.modified)[: self.top_n]

        # Duplicate group count
        if self.enable_hashing:
            seen: dict[str, int] = {}
            for f in result.files:
                if f.hash:
                    seen[f.hash] = seen.get(f.hash, 0) + 1
            result.duplicate_groups = sum(1 for c in seen.values() if c > 1)

    # ── Internal helpers ──────────────────────────────────────────────

    def _add_error(self, result: ScanResult, message: str) -> None:
        if len(result.errors) < self.max_errors:
            result.errors.append(message)
        elif not result.errors_truncated:
            result.errors.append(f"... additional errors truncated (limit {self.max_errors})")
            result.errors_truncated = True
        self.logger.warning(message)

    def _depth_of(self, path: Path) -> int:
        try:
            return len(path.relative_to(self.target_path).parts)
        except Exception:
            return 0

    def _detect_flags(self, name: str, st: os.stat_result) -> tuple[bool, bool]:
        hidden = name.startswith(".")
        system = False

        attrs = getattr(st, "st_file_attributes", 0)
        if attrs:
            hidden = hidden or bool(attrs & getattr(stat_module, "FILE_ATTRIBUTE_HIDDEN", 2))
            system = bool(attrs & getattr(stat_module, "FILE_ATTRIBUTE_SYSTEM", 4))

        return hidden, system

    def _should_ignore_path(self, path: Path, name: str) -> bool:
        if not self.ignore_patterns:
            return False

        lname = name.lower()

        if lname in self._ignore_names:
            return True

        if self._ignore_globs:
            posix = path.as_posix().lower()
            try:
                rel = path.relative_to(self.target_path).as_posix().lower()
            except Exception:
                rel = posix

            for pattern in self._ignore_globs:
                if (
                    fnmatch.fnmatch(posix, pattern)
                    or fnmatch.fnmatch(rel, pattern)
                    or fnmatch.fnmatch(lname, pattern)
                ):
                    return True

        return False

    def _new_hasher(self):
        try:
            return hashlib.blake2b(digest_size=16)
        except Exception:
            return hashlib.md5()

    def _compute_hash(
        self,
        path: Path,
        size: int,
        cancelled: Callable[[], bool],
    ) -> str | None:
        try:
            if self.hash_mode == "none":
                return None

            hasher = self._new_hasher()
            hasher.update(str(size).encode("utf-8"))

            if size == 0:
                return hasher.hexdigest()

            # FULL hash
            if self.hash_mode == "full" or size <= self.full_hash_max_bytes:
                with open(path, "rb") as fh:
                    chunk_count = 0
                    while True:
                        if cancelled():
                            return None
                        chunk = fh.read(self.chunk_size)
                        if not chunk:
                            break
                        hasher.update(chunk)
                        chunk_count += 1
                        if chunk_count % 8 == 0 and cancelled():
                            return None
                return hasher.hexdigest()

            # SMART hash: size + first 1MB + last 1MB
            if self.hash_mode == "smart":
                with open(path, "rb") as fh:
                    head = fh.read(self.chunk_size)
                    hasher.update(head)
                    if size > self.chunk_size * 2:
                        fh.seek(-self.chunk_size, os.SEEK_END)
                        tail = fh.read(self.chunk_size)
                        hasher.update(tail)
                return hasher.hexdigest()

            # FAST hash: first 1MB only
            with open(path, "rb") as fh:
                hasher.update(fh.read(self.chunk_size))
            return hasher.hexdigest()

        except Exception as exc:
            self.logger.warning("Hashing failed for %s: %s", path, exc)
            return None
