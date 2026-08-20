"""scanning engine for shelvr."""

from __future__ import annotations

import fnmatch
import hashlib
import mimetypes
import os
import stat as stat_module
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Literal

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

    # Pro metadata (backward-compatible defaults)
    is_hidden: bool = False
    is_system: bool = False
    is_symlink: bool = False
    depth: int = 0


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

    def to_dataframe(self):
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
                    "size_mb": f.size_mb,
                    "modified": f.modified,
                    "category": f.category,
                    "hash": f.hash,
                    "is_hidden": f.is_hidden,
                    "is_system": f.is_system,
                    "is_symlink": f.is_symlink,
                    "depth": f.depth,
                }
            )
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
    ".jpg": "image", ".jpeg": "image", ".png": "image", ".gif": "image",
    ".bmp": "image", ".svg": "image", ".webp": "image", ".ico": "image",
    ".tiff": "image", ".tif": "image", ".heic": "image", ".heif": "image",
    ".raw": "image", ".cr2": "image", ".nef": "image", ".arw": "image",
    ".dng": "image", ".avif": "image", ".jfif": "image",

    # Documents
    ".pdf": "document", ".doc": "document", ".docx": "document", ".odt": "document",
    ".rtf": "document", ".tex": "document", ".txt": "document", ".md": "document",
    ".markdown": "document", ".epub": "document", ".mobi": "document", ".azw": "document",
    ".azw3": "document", ".fb2": "document", ".pages": "document",

    # Spreadsheets
    ".xls": "spreadsheet", ".xlsx": "spreadsheet", ".csv": "spreadsheet",
    ".tsv": "spreadsheet", ".ods": "spreadsheet", ".numbers": "spreadsheet",

    # Presentations
    ".ppt": "presentation", ".pptx": "presentation", ".odp": "presentation",
    ".key": "presentation",

    # Video
    ".mp4": "video", ".avi": "video", ".mkv": "video", ".mov": "video",
    ".wmv": "video", ".flv": "video", ".webm": "video", ".m4v": "video",
    ".mpeg": "video", ".mpg": "video", ".3gp": "video", ".ts": "video",

    # Audio
    ".mp3": "audio", ".wav": "audio", ".flac": "audio", ".aac": "audio",
    ".ogg": "audio", ".wma": "audio", ".m4a": "audio", ".opus": "audio",
    ".aiff": "audio", ".aif": "audio", ".mid": "audio", ".midi": "audio",

    # Archives
    ".zip": "archive", ".rar": "archive", ".7z": "archive", ".tar": "archive",
    ".gz": "archive", ".bz2": "archive", ".xz": "archive", ".tgz": "archive",
    ".tbz2": "archive", ".txz": "archive", ".zst": "archive", ".lz": "archive",
    ".lzma": "archive", ".cab": "archive", ".iso": "archive", ".img": "archive",
    ".dmg": "archive", ".apk": "archive", ".xapk": "archive",

    # Code / text dev files
    ".py": "code", ".js": "code", ".ts": "code", ".jsx": "code", ".tsx": "code",
    ".html": "code", ".htm": "code", ".css": "code", ".scss": "code", ".sass": "code",
    ".less": "code", ".java": "code", ".c": "code", ".cpp": "code", ".h": "code",
    ".hpp": "code", ".cs": "code", ".go": "code", ".rs": "code", ".swift": "code",
    ".kt": "code", ".php": "code", ".rb": "code", ".sh": "code", ".bash": "code",
    ".zsh": "code", ".ps1": "code", ".sql": "code", ".json": "code", ".xml": "code",
    ".yaml": "code", ".yml": "code", ".toml": "code", ".ini": "code", ".cfg": "code",
    ".conf": "code", ".dockerfile": "code", ".makefile": "code", ".vue": "code",
    ".svelte": "code", ".astro": "code", ".ipynb": "code", ".lua": "code",
    ".pl": "code", ".r": "code", ".jl": "code", ".dart": "code", ".sol": "code",

    # Executables / installers
    ".exe": "executable", ".msi": "executable", ".pkg": "executable",
    ".deb": "executable", ".rpm": "executable", ".appimage": "executable",
    ".bat": "executable", ".cmd": "executable", ".bin": "executable",
    ".run": "executable", ".jar": "executable", ".ps1xml": "executable",

    # Fonts
    ".ttf": "font", ".otf": "font", ".woff": "font", ".woff2": "font", ".eot": "font",

    # 3D
    ".obj": "3d", ".fbx": "3d", ".stl": "3d", ".blend": "3d", ".dae": "3d",
    ".3ds": "3d", ".gltf": "3d", ".glb": "3d", ".usd": "3d", ".usda": "3d",
    ".usdz": "3d",

    # Design
    ".psd": "design", ".ai": "design", ".sketch": "design", ".fig": "design",
    ".xd": "design", ".afdesign": "design", ".afphoto": "design", ".kra": "design",

    # Databases
    ".db": "database", ".sqlite": "database", ".sqlite3": "database",
    ".mdb": "database", ".accdb": "database", ".db3": "database", ".s3db": "database",
}


def _guess_category(path: Path, ml_engine: MLEngine | None = None) -> str:
    name = path.name.lower()

    # Special compound extensions first
    for suffix, category in _SPECIAL_SUFFIXES:
        if name.endswith(suffix):
            return category

    # Normal extension map
    ext = path.suffix.lower()
    if ext in _EXTENSION_MAP:
        return _EXTENSION_MAP[ext]

    # Filename specials without extensions
    if name in {"makefile", "dockerfile", "rakefile", "gemfile", "procfile"}:
        return "code"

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

    # ML fallback only if available
    if ml_engine is not None and getattr(ml_engine, "is_available", False):
        try:
            predict_fn = getattr(ml_engine, "predict_category", None) or getattr(ml_engine, "predict", None)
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


# ────────────────────────────────
# Pro Scanner
# ────────────────────────────────

HashMode = Literal["none", "fast", "smart", "full"]


class FileScanner:
    """
    Professional file scanner.

    Drop-in compatible with existing shelvr usage:
        FileScanner(target_path, logger, ml_engine, enable_hashing)

    New optional pro features:
        - ignore_patterns / extra_ignore_patterns
        - hidden/system filtering
        - symlink policy
        - size filters
        - max_files guard
        - cancellation
        - smarter hashing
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
    ) -> None:
        self.target_path = target_path.expanduser().resolve()
        self.logger = logger
        self.ml_engine = ml_engine
        self.enable_hashing = enable_hashing

        # If ignore_patterns is None, use safe defaults.
        # If you pass [] explicitly, you get no base ignores.
        if ignore_patterns is None:
            base_patterns = list(self.DEFAULT_IGNORE_PATTERNS)
        else:
            base_patterns = list(ignore_patterns)

        if extra_ignore_patterns:
            base_patterns.extend(extra_ignore_patterns)

        self.ignore_patterns = base_patterns

        # Fast path for simple name-only ignores
        self._ignore_names = {
            p.lower()
            for p in self.ignore_patterns
            if p and "*" not in p and "?" not in p and "[" not in p and "/" not in p and "\\" not in p
        }

        # Glob/full-path patterns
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

        self.hash_mode: HashMode = hash_mode if hash_mode in {"none", "fast", "smart", "full"} else "smart"
        self.full_hash_max_bytes = max(0, int(full_hash_max_bytes))
        self.chunk_size = max(4096, int(chunk_size))

        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Cancel scanning as soon as possible."""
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

        last_emit = 0.0

        def emit_progress(pct: float, force: bool = False) -> None:
            nonlocal last_emit
            if progress_callback is None:
                return

            now = time.perf_counter()
            if not force and (now - last_emit) < 0.1:
                return

            last_emit = now
            try:
                progress_callback(max(0.0, min(100.0, float(pct))))
            except Exception:
                # Progress must never crash the scan.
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

        candidates: list[_Candidate] = []
        stack: list[Path] = [self.target_path]
        stop = False

        ml_engine = self.ml_engine if use_ml else None

        # ── Phase 1: Traversal ──
        while stack and not stop:
            if cancelled():
                break

            current = stack.pop()

            # Do not ignore the root target itself, but ignore children if matched.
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
                            name = entry.name
                            path = Path(entry.path)

                            # Directory handling
                            if entry.is_symlink():
                                # Do not traverse symlinked dirs unless explicitly asked.
                                if entry.is_dir(follow_symlinks=True):
                                    result.skipped_dirs += 1
                                    continue

                                if not self.include_symlinks:
                                    result.skipped_files += 1
                                    continue

                                try:
                                    st = entry.stat(follow_symlinks=True)
                                except OSError:
                                    result.skipped_files += 1
                                    continue

                                if stat_module.S_ISDIR(st.st_mode):
                                    result.skipped_dirs += 1
                                    continue

                                is_symlink = True

                            else:
                                if entry.is_dir(follow_symlinks=False):
                                    result.scanned_dirs += 1

                                    if recursive:
                                        if not self._should_ignore_path(path, name):
                                            stack.append(path)
                                        else:
                                            result.skipped_dirs += 1
                                    else:
                                        result.skipped_dirs += 1
                                    continue

                                if not entry.is_file(follow_symlinks=False):
                                    result.skipped_files += 1
                                    continue

                                try:
                                    st = entry.stat(follow_symlinks=False)
                                except OSError:
                                    result.skipped_files += 1
                                    continue

                                is_symlink = False

                            # Ignore file by patterns
                            if self._should_ignore_path(path, name):
                                result.skipped_files += 1
                                continue

                            hidden, system = self._detect_flags(name, st)

                            if not self.include_hidden and hidden:
                                result.skipped_files += 1
                                continue

                            if not self.include_system and system:
                                result.skipped_files += 1
                                continue

                            size = int(st.st_size)

                            if self.min_file_size and size < self.min_file_size:
                                result.skipped_files += 1
                                continue

                            if self.max_file_size and size > self.max_file_size:
                                result.skipped_files += 1
                                continue

                            if self.max_files and len(candidates) >= self.max_files:
                                self._add_error(
                                    result,
                                    f"Max file limit reached ({self.max_files}). Scan stopped early.",
                                )
                                stop = True
                                break

                            depth = self._depth_of(path)

                            candidates.append(
                                _Candidate(
                                    path=path,
                                    stat_result=st,
                                    is_symlink=is_symlink,
                                    is_hidden=hidden,
                                    is_system=system,
                                    depth=depth,
                                )
                            )

                        except OSError as exc:
                            result.skipped_files += 1
                            self._add_error(result, f"Entry error in {current}: {exc}")

                        # Light progress during traversal
                        if result.scanned_dirs and result.scanned_dirs % 250 == 0:
                            emit_progress(3.0)

            except PermissionError as exc:
                result.skipped_dirs += 1
                self._add_error(result, f"Permission denied: {current} ({exc})")
            except OSError as exc:
                result.skipped_dirs += 1
                self._add_error(result, f"Directory error: {current} ({exc})")

        emit_progress(8.0, force=True)

        total_candidates = len(candidates)
        if total_candidates == 0:
            result.cancelled = cancelled()
            result.elapsed = time.perf_counter() - start
            emit_progress(100.0, force=True)
            return result

        # ── Phase 2: Metadata + optional hashing ──
        for idx, cand in enumerate(candidates, start=1):
            if cancelled():
                break

            try:
                path = cand.path
                st = cand.stat_result

                size_bytes = int(st.st_size)
                modified = datetime.fromtimestamp(st.st_mtime)
                ext = path.suffix.lower()

                category = _guess_category(path, ml_engine=ml_engine)

                file_hash: str | None = None
                if self.enable_hashing and self.hash_mode != "none":
                    file_hash = self._compute_hash(path, size_bytes, cancelled)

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
                    is_hidden=cand.is_hidden,
                    is_system=cand.is_system,
                    is_symlink=cand.is_symlink,
                    depth=cand.depth,
                )

                result.files.append(info)
                result.total_size_bytes += size_bytes
                result.scanned_files += 1

            except Exception as exc:
                result.skipped_files += 1
                self._add_error(result, f"Skipped {cand.path}: {exc}")

            pct = 8.0 + (92.0 * (idx / total_candidates))
            emit_progress(pct)

        result.total_files = len(result.files)
        result.total_size_mb = round(result.total_size_bytes / (1024 * 1024), 2)
        result.cancelled = cancelled()
        result.elapsed = time.perf_counter() - start

        emit_progress(100.0, force=True)
        return result

    # ── Internal helpers ──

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
        hidden = False
        system = False

        if name.startswith("."):
            hidden = True

        attrs = getattr(st, "st_file_attributes", 0)
        if attrs:
            hidden = hidden or bool(attrs & getattr(stat_module, "FILE_ATTRIBUTE_HIDDEN", 2))
            system = bool(attrs & getattr(stat_module, "FILE_ATTRIBUTE_SYSTEM", 4))

        return hidden, system

    def _should_ignore_path(self, path: Path, name: str) -> bool:
        if not self.ignore_patterns:
            return False

        lname = name.lower()

        # Fast simple name matching
        if lname in self._ignore_names:
            return True

        # Glob / path matching
        if self._ignore_globs:
            posix = path.as_posix()
            lower_posix = posix.lower()

            try:
                rel = path.relative_to(self.target_path).as_posix()
            except Exception:
                rel = posix

            lower_rel = rel.lower()

            for pattern in self._ignore_globs:
                if (
                    fnmatch.fnmatch(lower_posix, pattern)
                    or fnmatch.fnmatch(lower_rel, pattern)
                    or fnmatch.fnmatch(lname, pattern)
                ):
                    return True

        return False

    def _new_hasher(self):
        # blake2b is fast and generally safer than md5 for duplicate fingerprinting.
        # We keep a 16-byte digest for compactness.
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

            # Include size in hash to reduce accidental collisions.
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

                        # Check cancellation occasionally, not every chunk.
                        if chunk_count % 8 == 0 and cancelled():
                            return None

                return hasher.hexdigest()

            # SMART hash:
            # size + first 1 MB + last 1 MB.
            # Much faster than full hashing for huge files, still much better than first-only.
            if self.hash_mode == "smart":
                with open(path, "rb") as fh:
                    head = fh.read(self.chunk_size)
                    hasher.update(head)

                    if size > self.chunk_size * 2:
                        fh.seek(-self.chunk_size, os.SEEK_END)
                        tail = fh.read(self.chunk_size)
                        hasher.update(tail)

                return hasher.hexdigest()

            # FAST hash:
            # closest to old behavior: first 1 MB only.
            with open(path, "rb") as fh:
                hasher.update(fh.read(self.chunk_size))

            return hasher.hexdigest()

        except Exception as exc:
            self.logger.warning("Hashing failed for %s: %s", path, exc)
            return None
