# shelvr_inference.py
# Proprietary Inference Engine for shelvr v3.0 (12 Categories)
# Copyright (c) 2026 Samuel.K. All Rights Reserved.

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import re
import time

class shelvrEngine:
    def __init__(self, model_path='./models/shelvr_stacker.joblib'):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load('./models/shelvr_scaler.joblib')
        self.kmeans = joblib.load('./models/shelvr_kmeans.joblib')
        self.le = joblib.load('./models/shelvr_label_encoder.joblib')

    def _calculate_shannon_entropy(self, filepath: str, sample_size=4096):
        """Reads actual file bytes and returns entropy (0.0 to 1.0)."""
        try:
            with open(filepath, 'rb') as f:
                data = f.read(sample_size)
            if not data:
                return 0.0
            freq = np.frombuffer(data, dtype=np.uint8)
            counts = np.bincount(freq, minlength=256)
            probs = counts / len(data)
            entropy = -np.sum(probs * np.log2(probs + 1e-12))
            return min(entropy / 8.0, 1.0)
        except:
            return 0.85

    def _extract_features_from_path(self, filepath: str):
        p = Path(filepath)
        filename = p.name
        ext = p.suffix.lower()
        stat = p.stat() if p.exists() else None
        size_kb = stat.st_size / 1024 if stat else 100

        # Real entropy (The secret weapon)
        entropy = self._calculate_shannon_entropy(filepath)

        mod_time = stat.st_mtime if stat else time.time()
        dt = pd.Timestamp(mod_time, unit='s')

        # ---- 18 EXACT FEATURES (Must match training) ----
        doc_like_exts = ['.pdf', '.docx', '.txt', '.md', '.rtf', '.odt', '.pages', '.key', '.doc', '.wps', '.wpd',
                        '.xls', '.xlsx', '.ods', '.csv', '.tsv', '.ppt', '.pptx', '.odp', '.key', '.pps']
        
        feature_dict = {
            'size_kb': size_kb,
            'entropy': entropy,
            'mod_day': dt.day,
            'mod_hour': dt.hour,
            'mod_weekday': dt.weekday(),
            'name_len': len(filename),
            'num_digits': sum(c.isdigit() for c in filename),
            'num_underscores': filename.count('_'),
            'num_dots': max(0, filename.count('.') - 1),
            'has_date': int(any(c.isdigit() for c in filename) and len(filename) > 8),
            'has_README': int('readme' in filename.lower() or 'license' in filename.lower()),
            'size_log': np.log1p(size_kb),
            'hour_sin': np.sin(2 * np.pi * dt.hour / 24),
            'hour_cos': np.cos(2 * np.pi * dt.hour / 24),
            'day_sin': np.sin(2 * np.pi * dt.weekday() / 7),
            'day_cos': np.cos(2 * np.pi * dt.weekday() / 7),
            'ext_len': len(ext),
            'is_doc_ext': 1 if ext in doc_like_exts else 0,
        }
        return pd.DataFrame([feature_dict])

    def predict(self, filepath: str):
        """Predict the category for a single file."""
        X = self._extract_features_from_path(filepath)
        X_scaled = self.scaler.transform(X)
        cluster = self.kmeans.predict(X_scaled)
        X_final = np.column_stack((X_scaled, cluster))
        pred_enc = self.model.predict(X_final)[0]
        return self.le.inverse_transform([pred_enc])[0]
