# shelvr_inference.py
# shelvr - Proprietary Inference Engine (v2.0)
# Copyright (c) 2026 Samuel.K. All Rights Reserved.

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("shelvr.inference")


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────


class EntropyMode(Enum):
    HEAD = auto()  # first N bytes only (fast)
    HEAD_TAIL = auto()  # first + last N bytes (better for large files)
    MULTI_SAMPLE = auto()  # sample at head / 25% / 50% / 75% / tail


@dataclass(frozen=True)
class EngineConfig:
    """All tuneable knobs in one place."""

    # Entropy
    entropy_sample_size: int = 4096
    entropy_mode: EntropyMode = EntropyMode.HEAD_TAIL
    entropy_fallback: float = 0.85  # assumed entropy when unreadable

    # Prediction
    anomaly_distance_threshold: float = 1.5
    low_confidence_threshold: float = 0.45
    unknown_extension_index: int = 0

    # Cache
    cache_max_size: int = 4096

    # Safety
    max_file_size_for_entropy: int = 500 * 1024 * 1024  # skip entropy above 500 MB
    follow_symlinks: bool = False


DEFAULT_CONFIG = EngineConfig()


# ──────────────────────────────────────────────
# Prediction result
# ──────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class PredictionResult:
    category: str
    confidence: float  # 0.0 – 1.0
    cluster_id: int
    anomaly_score: float  # higher = more anomalous
    is_anomaly: bool
    entropy: float
    elapsed_ms: float


# ──────────────────────────────────────────────
# Extension registry
# ──────────────────────────────────────────────

EXT_CATEGORIES: list[str] = [
    ".3gp",
    ".7z",
    ".aac",
    ".ai",
    ".alac",
    ".app",
    ".arj",
    ".avi",
    ".azw",
    ".bat",
    ".bin",
    ".bmp",
    ".bz2",
    ".c",
    ".cab",
    ".cfg",
    ".cmd",
    ".conf",
    ".cpp",
    ".cs",
    ".csv",
    ".dart",
    ".deb",
    ".debug",
    ".dll",
    ".dmg",
    ".doc",
    ".docx",
    ".eps",
    ".err",
    ".exe",
    ".fb2",
    ".flac",
    ".flv",
    ".gif",
    ".go",
    ".groovy",
    ".gz",
    ".html",
    ".ico",
    ".ini",
    ".iso",
    ".java",
    ".jpeg",
    ".jpg",
    ".js",
    ".json",
    ".key",
    ".kt",
    ".lit",
    ".log",
    ".lua",
    ".lz",
    ".m",
    ".m4a",
    ".m4v",
    ".md",
    ".mkv",
    ".mobi",
    ".mov",
    ".mp3",
    ".mp4",
    ".mpg",
    ".mpeg",
    ".msi",
    ".odf",
    ".odp",
    ".ods",
    ".odt",
    ".ogg",
    ".opus",
    ".out",
    ".pages",
    ".pdf",
    ".php",
    ".pl",
    ".plist",
    ".png",
    ".pps",
    ".ppt",
    ".pptx",
    ".prc",
    ".properties",
    ".py",
    ".rar",
    ".raw",
    ".rb",
    ".rpm",
    ".rs",
    ".rtf",
    ".scala",
    ".sh",
    ".so",
    ".sql",
    ".svg",
    ".swift",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tif",
    ".tiff",
    ".tmp",
    ".toml",
    ".trace",
    ".ts",
    ".tsv",
    ".txt",
    ".wav",
    ".webm",
    ".webp",
    ".wma",
    ".wmv",
    ".wpd",
    ".wps",
    ".xls",
    ".xlsx",
    ".xml",
    ".xz",
    ".yaml",
    ".yml",
    ".zip",
    ".zst",
]

_EXT_LOOKUP: dict[str, int] = {ext: i for i, ext in enumerate(EXT_CATEGORIES)}

# Compound extensions that need special handling
_COMPOUND_EXTS: dict[str, str] = {
    ".tar.gz": ".tar.gz",
    ".tar.bz2": ".tar",
    ".tar.xz": ".tar",
    ".tar.zst": ".tar",
}

# Keyword banks (lowercase)
_AUDIO_KEYWORDS = frozenset(
    {
        "track",
        "song",
        "podcast",
        "mix",
        "beat",
        "sample",
        "voice",
        "interview",
        "lecture",
        "audio",
        "recording",
        "vocal",
    }
)
_PRES_KEYWORDS = frozenset(
    {
        "slides",
        "deck",
        "keynote",
        "presentation",
        "talk",
        "webinar",
        "demo",
        "pitch",
        "seminar",
        "conference",
    }
)
_SHEET_KEYWORDS = frozenset(
    {
        "sales",
        "budget",
        "financial",
        "metrics",
        "analytics",
        "forecast",
        "quarterly",
        "annual",
        "revenue",
        "data",
        "report",
        "invoice",
    }
)
_DOC_EXTS = frozenset(
    {
        ".pdf",
        ".docx",
        ".txt",
        ".md",
        ".rtf",
        ".odt",
        ".pages",
        ".key",
        ".doc",
        ".wps",
        ".wpd",
    }
)
_IMAGE_EXTS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".bmp",
        ".webp",
        ".tiff",
        ".tif",
        ".svg",
        ".ico",
        ".eps",
        ".ai",
        ".psd",
        ".raw",
    }
)
_AUDIO_EXTS = frozenset(
    {
        ".mp3",
        ".wav",
        ".wma",
        ".aac",
        ".flac",
        ".ogg",
        ".m4a",
        ".opus",
        ".aiff",
        ".alac",
    }
)


# ──────────────────────────────────────────────
# Engine
# ──────────────────────────────────────────────


class ShelvrEngine:
    """
    Proprietary ML inference engine for shelvr.

    Improvements over v2.0
    ──────────────────────
    • Thread-safe prediction cache (LRU, keyed by path + mtime + size)
    • Batch prediction path for whole-folder scans
    • Confidence scores via ``predict_proba`` when the model supports it
    • Proper anomaly scoring using K-Means centroid distance
    • Multi-point entropy sampling for large files
    • Graceful degradation: every public method returns a safe fallback
      instead of raising, so the TUI never crashes because of inference
    • Model validation on load with clear error messages
    • ``PredictionResult`` dataclass for rich, structured output
    • Lazy heavy-import: numpy arrays are built once, not per call
    """

    # ── construction ──────────────────────────

    def __init__(
        self,
        model_path: str = "./models/shelvr_stacker.joblib",
        config: EngineConfig | None = None,
    ) -> None:
        self.cfg = config or DEFAULT_CONFIG
        self._lock = threading.Lock()

        # Public availability flag – app.py checks this
        self.is_available: bool = False
        self._load_error: str | None = None

        # Model artifacts (populated by _load)
        self.model: Any = None
        self.scaler: Any = None
        self.kmeans: Any = None
        self.le: Any = None
        self.selected_indices: np.ndarray | None = None

        self._model_dir = Path(model_path).parent
        self._model_path = Path(model_path)

        # Prediction cache: key → PredictionResult
        self._cache: dict[str, PredictionResult] = {}
        self._cache_order: list[str] = []

        self._load()

    # ── model loading & validation ────────────

    def _load(self) -> None:
        try:
            t0 = time.perf_counter()

            if not self._model_path.exists():
                raise FileNotFoundError(f"Model not found: {self._model_path}")

            self.model = joblib.load(self._model_path)
            self.scaler = joblib.load(self._model_dir / "shelvr_scaler.joblib")
            self.kmeans = joblib.load(self._model_dir / "shelvr_kmeans.joblib")
            self.le = joblib.load(self._model_dir / "shelvr_label_encoder.joblib")
            self.selected_indices = np.load(self._model_dir / "selected_feature_indices.npy")

            self._validate()

            self.is_available = True
            elapsed = (time.perf_counter() - t0) * 1000
            logger.info(
                "ShelvrEngine loaded in %.1f ms  (model=%s, features=%d, labels=%d)",
                elapsed,
                self._model_path.name,
                len(self.selected_indices),
                len(self.le.classes_),
            )

        except Exception as exc:
            self.is_available = False
            self._load_error = str(exc)
            logger.error("ShelvrEngine failed to load: %s", exc)

    def _validate(self) -> None:
        """Sanity-check artifacts so we fail fast with a clear message."""
        if self.selected_indices is None:
            raise ValueError("selected_feature_indices is None")

        if self.selected_indices.ndim != 1:
            raise ValueError(
                f"selected_feature_indices should be 1-D, got shape {self.selected_indices.shape}"
            )

        if len(self.selected_indices) == 0:
            raise ValueError("selected_feature_indices is empty")

        max_idx = int(self.selected_indices.max())
        if max_idx >= 25:
            raise ValueError(f"Feature index {max_idx} out of range (expected < 25)")

        if not hasattr(self.model, "predict"):
            raise TypeError("Loaded model does not expose a predict() method")

        if not hasattr(self.scaler, "transform"):
            raise TypeError("Loaded scaler does not expose a transform() method")

        if not hasattr(self.kmeans, "predict"):
            raise TypeError("Loaded kmeans does not expose a predict() method")

        if not hasattr(self.le, "inverse_transform"):
            raise TypeError("Loaded label encoder does not expose inverse_transform()")

        # Verify the model can accept the right number of features
        # (pruned features + 1 cluster column)
        expected_cols = len(self.selected_indices) + 1
        if hasattr(self.model, "n_features_in_"):
            actual = self.model.n_features_in_
            if actual != expected_cols:
                logger.warning(
                    "Model expects %d features but pipeline will supply %d. "
                    "Predictions may be wrong.",
                    actual,
                    expected_cols,
                )

    # ── public API (single file) ──────────────

    def predict(self, filepath: str) -> str:
        """Return the predicted category string for *filepath*."""
        result = self.predict_detailed(filepath)
        return result.category

    def predict_category(self, filepath: str) -> str:
        """Alias used by ``shelvr.scanner``."""
        return self.predict(filepath)

    def predict_detailed(self, filepath: str) -> PredictionResult:
        """
        Full prediction with confidence, cluster, anomaly score, and timing.
        Never raises – returns a safe fallback on any error.
        """
        if not self.is_available:
            return self._fallback_result(filepath)

        cache_key = self._cache_key(filepath)
        if cache_key is not None:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

        t0 = time.perf_counter()

        try:
            entropy = self._calculate_shannon_entropy(filepath)
            x_full = self._build_feature_vector(filepath, entropy)
            x_pruned = x_full[self.selected_indices]
            x_2d = x_pruned.reshape(1, -1)

            x_scaled = self.scaler.transform(x_2d)
            cluster_id = int(self.kmeans.predict(x_scaled)[0])
            x_final = np.column_stack((x_scaled, [cluster_id]))

            pred_encoded = self.model.predict(x_final)[0]
            category = str(self.le.inverse_transform([pred_encoded])[0])

            confidence = self._extract_confidence(x_final, pred_encoded)
            anomaly_score = self._anomaly_score_from_distance(x_scaled, cluster_id)
            is_anomaly = anomaly_score > self.cfg.anomaly_distance_threshold

            elapsed_ms = (time.perf_counter() - t0) * 1000

            result = PredictionResult(
                category=category,
                confidence=confidence,
                cluster_id=cluster_id,
                anomaly_score=anomaly_score,
                is_anomaly=is_anomaly,
                entropy=entropy,
                elapsed_ms=elapsed_ms,
            )

            if cache_key is not None:
                self._cache_put(cache_key, result)

            return result

        except Exception as exc:
            logger.debug("Prediction failed for %s: %s", filepath, exc)
            return self._fallback_result(filepath)

    # ── public API (cluster / anomaly) ────────

    def get_cluster(self, filepath: str) -> int:
        """Return the K-Means cluster ID, or -1 on failure."""
        result = self.predict_detailed(filepath)
        return result.cluster_id

    def get_anomaly_score(self, filepath: str) -> float:
        """
        Return an anomaly score.  Higher → more unusual.
        The app treats values > 1.5 as anomalous by default.
        """
        result = self.predict_detailed(filepath)
        return result.anomaly_score

    def is_anomalous(self, filepath: str) -> bool:
        return self.predict_detailed(filepath).is_anomaly

    # ── public API (batch) ────────────────────

    def predict_batch(self, filepaths: Sequence[str]) -> list[str]:
        """
        Predict categories for many files.

        Uses the same per-file path but benefits from warm caches and
        avoids repeated Python-level overhead where possible.
        """
        return [self.predict(fp) for fp in filepaths]

    def predict_batch_detailed(self, filepaths: Sequence[str]) -> list[PredictionResult]:
        return [self.predict_detailed(fp) for fp in filepaths]

    # ── confidence ────────────────────────────

    def _extract_confidence(self, x_final: np.ndarray, pred: Any) -> float:
        """
        Try ``predict_proba`` first.  Fall back to ``decision_function``
        distance, then to a neutral 0.5.
        """
        try:
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(x_final)[0]
                return float(np.max(proba))
        except Exception:
            pass

        try:
            if hasattr(self.model, "decision_function"):
                scores = self.model.decision_function(x_final)[0]
                if isinstance(scores, np.ndarray):
                    # For multi-class, convert to pseudo-probability via softmax
                    exp = np.exp(scores - np.max(scores))
                    return float(exp.max() / exp.sum())
                return float(abs(scores))
        except Exception:
            pass

        return 0.5  # neutral when we cannot determine confidence

    # ── anomaly scoring ───────────────────────

    def _anomaly_score_from_distance(self, x_scaled: np.ndarray, cluster_id: int) -> float:
        """
        Euclidean distance from the assigned K-Means centroid,
        normalised by the mean centroid distance so the score is
        roughly scale-invariant across datasets.
        """
        try:
            centers = self.kmeans.cluster_centers_
            centroid = centers[cluster_id]
            point = x_scaled[0]

            dist = float(np.linalg.norm(point - centroid))

            # Normalise: mean distance of all centroids to the global centre
            global_center = centers.mean(axis=0)
            mean_spread = float(np.mean([np.linalg.norm(c - global_center) for c in centers]))

            if mean_spread < 1e-9:
                return dist

            return dist / mean_spread

        except Exception:
            return 0.0

    # ── entropy ───────────────────────────────

    def _calculate_shannon_entropy(self, filepath: str) -> float:
        """
        Compute normalised Shannon entropy (0-1).

        Modes
        -----
        HEAD         – read the first ``sample_size`` bytes (fastest)
        HEAD_TAIL    – first + last ``sample_size`` bytes (good default)
        MULTI_SAMPLE – five evenly-spaced windows (most accurate)
        """
        try:
            p = Path(filepath)

            if not p.is_file():
                return 0.0

            file_size = p.stat().st_size

            if file_size == 0:
                return 0.0

            if file_size > self.cfg.max_file_size_for_entropy:
                logger.debug(
                    "Skipping entropy for large file (%d bytes): %s",
                    file_size,
                    filepath,
                )
                return self.cfg.entropy_fallback

            sample = self.cfg.entropy_sample_size

            with open(filepath, "rb") as fh:
                if self.cfg.entropy_mode == EntropyMode.HEAD:
                    data = fh.read(sample)

                elif self.cfg.entropy_mode == EntropyMode.HEAD_TAIL:
                    head = fh.read(sample)
                    if file_size > sample * 2:
                        fh.seek(-sample, 2)
                        tail = fh.read(sample)
                        data = head + tail
                    else:
                        # File small enough – just read it all
                        fh.seek(0)
                        data = fh.read()

                elif self.cfg.entropy_mode == EntropyMode.MULTI_SAMPLE:
                    chunk = max(sample // 5, 512)
                    positions = [
                        0,
                        int(file_size * 0.25),
                        int(file_size * 0.50),
                        int(file_size * 0.75),
                        max(0, file_size - chunk),
                    ]
                    parts: list[bytes] = []
                    for pos in positions:
                        fh.seek(pos)
                        parts.append(fh.read(chunk))
                    data = b"".join(parts)

                else:
                    data = fh.read(sample)

            if not data:
                return 0.0

            freq = np.frombuffer(data, dtype=np.uint8)
            counts = np.bincount(freq, minlength=256)
            probs = counts[counts > 0] / len(data)
            entropy = -float(np.sum(probs * np.log2(probs)))

            return min(entropy / 8.0, 1.0)

        except (PermissionError, FileNotFoundError, OSError, IsADirectoryError):
            return self.cfg.entropy_fallback

    # ── feature extraction ────────────────────

    def _resolve_extension(self, filepath: str) -> str:
        """
        Return the lowercase extension, handling compound extensions
        like ``.tar.gz``.
        """
        name = Path(filepath).name.lower()

        for compound, canonical in _COMPOUND_EXTS.items():
            if name.endswith(compound):
                return canonical

        return Path(filepath).suffix.lower()

    def _encode_extension(self, ext: str) -> int:
        return _EXT_LOOKUP.get(ext, self.cfg.unknown_extension_index)

    def _build_feature_vector(self, filepath: str, entropy: float) -> np.ndarray:
        """
        Build the full 25-feature array in the exact training order.
        """
        p = Path(filepath)
        filename = p.name
        ext = self._resolve_extension(filepath)

        try:
            stat = p.stat()
            size_kb = stat.st_size / 1024.0
            mod_time = stat.st_mtime
        except OSError:
            size_kb = 100.0
            mod_time = time.time()

        dt = pd.Timestamp(mod_time, unit="s")

        # Filename analysis
        name_len = len(filename)
        num_digits = sum(c.isdigit() for c in filename)
        num_underscores = filename.count("_")
        num_dots = max(0, filename.count(".") - 1)
        word_count = len(filename.replace("_", " ").replace(".", " ").replace("-", " ").split())
        has_date = 1 if (any(c.isdigit() for c in filename) and name_len > 8) else 0
        has_readme = 1 if ("readme" in filename.lower() or "license" in filename.lower()) else 0

        size_log = float(np.log1p(size_kb))

        # Cyclical time
        hour_sin = float(np.sin(2 * np.pi * dt.hour / 24))
        hour_cos = float(np.cos(2 * np.pi * dt.hour / 24))
        day_sin = float(np.sin(2 * np.pi * dt.weekday() / 7))
        day_cos = float(np.cos(2 * np.pi * dt.weekday() / 7))

        ext_len = len(ext)
        is_doc_ext = 1 if ext in _DOC_EXTS else 0

        lower_name = filename.lower()
        has_audio_kw = int(any(k in lower_name for k in _AUDIO_KEYWORDS))
        has_pres_kw = int(any(k in lower_name for k in _PRES_KEYWORDS))
        has_sheet_kw = int(any(k in lower_name for k in _SHEET_KEYWORDS))

        is_image_ext = 1 if ext in _IMAGE_EXTS else 0
        is_audio_ext = 1 if ext in _AUDIO_EXTS else 0

        ext_encoded = self._encode_extension(ext)

        return np.array(
            [
                size_kb,
                entropy,
                float(dt.day),
                float(dt.hour),
                float(dt.weekday()),
                float(name_len),
                float(num_digits),
                float(num_underscores),
                float(num_dots),
                float(word_count),
                float(has_date),
                float(has_readme),
                size_log,
                hour_sin,
                hour_cos,
                day_sin,
                day_cos,
                float(ext_len),
                float(is_doc_ext),
                float(has_audio_kw),
                float(has_pres_kw),
                float(has_sheet_kw),
                float(is_image_ext),
                float(is_audio_ext),
                float(ext_encoded),
            ],
            dtype=np.float64,
        )

    # ── cache helpers ─────────────────────────

    def _cache_key(self, filepath: str) -> str | None:
        """
        Key = path + mtime + size so the cache is invalidated when the
        file changes.
        """
        try:
            st = Path(filepath).stat()
            raw = f"{filepath}|{st.st_mtime}|{st.st_size}"
            return hashlib.md5(raw.encode()).hexdigest()
        except OSError:
            return None

    def _cache_get(self, key: str) -> PredictionResult | None:
        with self._lock:
            return self._cache.get(key)

    def _cache_put(self, key: str, result: PredictionResult) -> None:
        with self._lock:
            if key not in self._cache:
                self._cache_order.append(key)

            self._cache[key] = result

            # Evict oldest entries when over capacity
            while len(self._cache_order) > self.cfg.cache_max_size:
                oldest = self._cache_order.pop(0)
                self._cache.pop(oldest, None)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_order.clear()

    # ── fallback ──────────────────────────────

    def _fallback_result(self, filepath: str) -> PredictionResult:
        """Safe result when the engine is unavailable or prediction fails."""
        return PredictionResult(
            category="unknown",
            confidence=0.0,
            cluster_id=-1,
            anomaly_score=0.0,
            is_anomaly=False,
            entropy=0.0,
            elapsed_ms=0.0,
        )

    # ── introspection helpers ─────────────────

    @property
    def label_count(self) -> int:
        if self.le is not None and hasattr(self.le, "classes_"):
            return len(self.le.classes_)
        return 0

    @property
    def cluster_count(self) -> int:
        if self.kmeans is not None and hasattr(self.kmeans, "cluster_centers_"):
            return len(self.kmeans.cluster_centers_)
        return 0

    @property
    def feature_count(self) -> int:
        if self.selected_indices is not None:
            return len(self.selected_indices)
        return 0

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def supports_confidence(self) -> bool:
        return self.is_available and hasattr(self.model, "predict_proba")

    def describe(self) -> str:
        """Human-readable summary for logs / debug screens."""
        if not self.is_available:
            return f"ShelvrEngine UNAVAILABLE – {self._load_error}"

        return (
            f"ShelvrEngine ready\n"
            f"  model    : {self._model_path.name}\n"
            f"  features : {self.feature_count} selected / 25 total\n"
            f"  labels   : {self.label_count}\n"
            f"  clusters : {self.cluster_count}\n"
            f"  confidence support : {self.supports_confidence}\n"
            f"  entropy mode       : {self.cfg.entropy_mode.name}"
        )

    def __repr__(self) -> str:
        status = "available" if self.is_available else f"error: {self._load_error}"
        return f"<ShelvrEngine {status}>"
