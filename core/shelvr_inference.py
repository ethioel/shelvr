# shelvr_inference.py
# shelvr - Proprietary Inference Engine (v2.0)
# Copyright (c) 2026 Samuel.K. All Rights Reserved.
# This file contains trade secrets. Obfuscate before distribution.

import time
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd


class ShelvrEngine:
    def __init__(self, model_path: str = "./models/shelvr_stacker.joblib") -> None:
        """
        Load the pruned model artifacts.
        Expects the following files in ./models/:
            - shelvr_stacker.joblib
            - shelvr_scaler.joblib
            - shelvr_kmeans.joblib
            - shelvr_label_encoder.joblib
            - selected_feature_indices.npy
        """
        self.model = joblib.load(model_path)
        model_dir = Path(model_path).parent
        self.scaler = joblib.load(model_dir / "shelvr_scaler.joblib")
        self.kmeans = joblib.load(model_dir / "shelvr_kmeans.joblib")
        self.le = joblib.load(model_dir / "shelvr_label_encoder.joblib")
        self.selected_indices = np.load(model_dir / "selected_feature_indices.npy")

        # Full extension list used during training (hardcoded for encoding)
        self.ext_categories = [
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

    def _calculate_shannon_entropy(self, filepath: str, sample_size: int = 4096) -> float:
        """
        Read the first `sample_size` bytes of a file and compute Shannon entropy (0-1).
        Returns 0.85 as fallback for unreadable files (assumed high entropy).
        """
        try:
            with open(filepath, "rb") as f:
                data = f.read(sample_size)
            if not data:
                return 0.0
            freq = np.frombuffer(data, dtype=np.uint8)
            counts = np.bincount(freq, minlength=256)
            probs = counts / len(data)
            entropy = -np.sum(probs * np.log2(probs + 1e-12))
            return float(min(entropy / 8.0, 1.0))
        except (PermissionError, FileNotFoundError, OSError):
            return 0.85

    def _encode_extension(self, ext: str) -> int:
        """
        Map extension to the integer code used during training.
        Returns 0 for unknown extensions.
        """
        try:
            return self.ext_categories.index(ext)
        except ValueError:
            return 0

    def _extract_features_from_path(self, filepath: str) -> np.ndarray[Any, Any]:
        """
        Extract all 25 features from a file, then prune to the selected indices.
        Returns a numpy array of shape (1, K) where K = len(selected_indices).
        """
        p = Path(filepath)
        filename = p.name
        ext = p.suffix.lower()
        stat = p.stat() if p.exists() else None
        size_kb = stat.st_size / 1024.0 if stat else 100.0
        mod_time = stat.st_mtime if stat else time.time()
        dt = pd.Timestamp(mod_time, unit="s")

        # ---- REAL ENTROPY (the secret sauce) ----
        entropy = self._calculate_shannon_entropy(filepath)

        # ---- FILENAME ANALYSIS ----
        name_len = len(filename)
        num_digits = sum(c.isdigit() for c in filename)
        num_underscores = filename.count("_")
        num_dots = max(0, filename.count(".") - 1)  # exclude the main extension dot
        word_count = len(filename.replace("_", " ").replace(".", " ").replace("-", " ").split())
        has_date = 1 if (any(c.isdigit() for c in filename) and len(filename) > 8) else 0
        has_readme = 1 if ("readme" in filename.lower() or "license" in filename.lower()) else 0

        # ---- LOG SIZE ----
        size_log = np.log1p(size_kb)

        # ---- CYCLICAL TIME FEATURES ----
        hour_sin = np.sin(2 * np.pi * dt.hour / 24)
        hour_cos = np.cos(2 * np.pi * dt.hour / 24)
        day_sin = np.sin(2 * np.pi * dt.weekday() / 7)
        day_cos = np.cos(2 * np.pi * dt.weekday() / 7)

        # ---- EXTENSION FEATURES ----
        ext_len = len(ext)

        # Document-like extension list
        doc_like_exts = [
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
        ]
        is_doc_ext = 1 if ext in doc_like_exts else 0

        # Keyword flags
        audio_keywords = [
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
        ]
        pres_keywords = [
            "slides",
            "deck",
            "keynote",
            "presentation",
            "talk",
            "webinar",
            "demo",
            "pitch",
        ]
        sheet_keywords = [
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
        ]

        has_audio_kw = int(any(k in filename.lower() for k in audio_keywords))
        has_pres_kw = int(any(k in filename.lower() for k in pres_keywords))
        has_sheet_kw = int(any(k in filename.lower() for k in sheet_keywords))

        # Exact extension matches
        image_exts = [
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
        ]
        audio_exts = [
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
        ]
        is_image_ext = 1 if ext in image_exts else 0
        is_audio_ext = 1 if ext in audio_exts else 0

        # ---- EXTENSION ENCODING ----
        ext_encoded = self._encode_extension(ext)

        # ---- BUILD THE FULL 25-FEATURE ARRAY (exact order from training) ----
        full_features = [
            size_kb,
            entropy,
            dt.day,
            dt.hour,
            dt.weekday(),
            name_len,
            num_digits,
            num_underscores,
            num_dots,
            word_count,
            has_date,
            has_readme,
            size_log,
            hour_sin,
            hour_cos,
            day_sin,
            day_cos,
            ext_len,
            is_doc_ext,
            has_audio_kw,
            has_pres_kw,
            has_sheet_kw,
            is_image_ext,
            is_audio_ext,
            ext_encoded,
        ]

        # Convert to numpy and prune
        full_array = np.array(full_features)
        pruned_array = full_array[self.selected_indices]

        # Return as (1, K) for scaler
        return cast("np.ndarray[Any, Any]", pruned_array.reshape(1, -1))

    def predict(self, filepath: str) -> str:
        """
        Predict the category (string) for a single file.
        """
        # 1. Extract pruned features
        x_pruned = self._extract_features_from_path(filepath)

        # 2. Scale
        x_scaled = self.scaler.transform(x_pruned)

        # 3. Get K‑Means cluster
        cluster = self.kmeans.predict(x_scaled)

        # 4. Combine features (pruned + cluster)
        x_final = np.column_stack((x_scaled, cluster))

        # 5. Predict
        pred_encoded = self.model.predict(x_final)[0]

        # 6. Decode to original category name
        return str(self.le.inverse_transform([pred_encoded])[0])
