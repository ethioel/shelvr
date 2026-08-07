# shelvr_inference.py
# shelvr v1
# Copyright (c) 2026 Samuel.K. All Rights Reserved.

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import time

class shelvrEngine:
    def __init__(self, model_path='./models/shelvr_stacker.joblib'):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load('./models/shelvr_scaler.joblib')
        self.kmeans = joblib.load('./models/shelvr_kmeans.joblib')
        self.le = joblib.load('./models/shelvr_label_encoder.joblib')
        # For robustness, we predefine the exact extension list.
        self.ext_categories = [
            '.3gp', '.7z', '.aac', '.ai', '.alac', '.app', '.arj', '.avi', '.azw',
            '.bat', '.bin', '.bmp', '.bz2', '.c', '.cab', '.cfg', '.cmd', '.conf',
            '.cpp', '.cs', '.csv', '.dart', '.deb', '.debug', '.dll', '.dmg', '.doc',
            '.docx', '.eps', '.err', '.exe', '.fb2', '.flac', '.flv', '.gif', '.go',
            '.groovy', '.gz', '.html', '.ico', '.ini', '.iso', '.java', '.jpeg',
            '.jpg', '.js', '.json', '.key', '.kt', '.lit', '.log', '.lua', '.lz',
            '.m', '.m4a', '.m4v', '.md', '.mkv', '.mobi', '.mov', '.mp3', '.mp4',
            '.mpg', '.mpeg', '.msi', '.odf', '.odp', '.ods', '.odt', '.ogg', '.opus',
            '.out', '.pages', '.pdf', '.php', '.pl', '.plist', '.png', '.pps', '.ppt',
            '.pptx', '.prc', '.properties', '.py', '.rar', '.raw', '.rb', '.rpm',
            '.rs', '.rtf', '.scala', '.sh', '.so', '.sql', '.svg', '.swift', '.tar',
            '.tar.gz', '.tgz', '.tif', '.tiff', '.tmp', '.toml', '.trace', '.ts',
            '.tsv', '.txt', '.v1', '.v2', '.wav', '.webm', '.webp', '.wma', '.wmv',
            '.wpd', '.wps', '.xls', '.xlsx', '.xml', '.xz', '.yaml', '.yml', '.zip', '.zst'
        ]

    def _calculate_shannon_entropy(self, filepath: str, sample_size=4096):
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

    def _encode_extension(self, ext: str):
        """Returns the exact integer code used during training."""
        try:
            return self.ext_categories.index(ext)
        except ValueError:
            # If extension is unknown, we use 0 as default fallback
            return 0

    def _extract_features_from_path(self, filepath: str):
        p = Path(filepath)
        filename = p.name
        ext = p.suffix.lower()
        stat = p.stat() if p.exists() else None
        size_kb = stat.st_size / 1024 if stat else 100

        entropy = self._calculate_shannon_entropy(filepath)
        mod_time = stat.st_mtime if stat else time.time()
        dt = pd.Timestamp(mod_time, unit='s')

        # ---- 24 EXACT FEATURES (Must match training) ----
        doc_like = ['.pdf', '.docx', '.txt', '.md', '.rtf', '.odt', '.pages', '.key', '.doc', '.wps', '.wpd']
        image_exts = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.tif', '.svg', '.ico', '.eps', '.ai', '.psd', '.raw']
        audio_exts = ['.mp3', '.wav', '.wma', '.aac', '.flac', '.ogg', '.m4a', '.opus', '.aiff', '.alac']
        
        audio_keywords = ['track', 'song', 'podcast', 'mix', 'beat', 'sample', 'voice', 'interview', 'lecture', 'audio']
        pres_keywords = ['slides', 'deck', 'keynote', 'presentation', 'talk', 'webinar', 'demo', 'pitch']
        sheet_keywords = ['sales', 'budget', 'financial', 'metrics', 'analytics', 'forecast', 'quarterly', 'annual', 'revenue', 'data']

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
            'is_doc_ext': 1 if ext in doc_like else 0,
            'has_audio_keyword': int(any(k in filename.lower() for k in audio_keywords)),
            'has_presentation_keyword': int(any(k in filename.lower() for k in pres_keywords)),
            'has_spreadsheet_keyword': int(any(k in filename.lower() for k in sheet_keywords)),
            'is_image_ext': 1 if ext in image_exts else 0,
            'is_audio_ext': 1 if ext in audio_exts else 0,
            # ---------- THE 1.0 FEATURE ----------
            'ext_encoded': self._encode_extension(ext),
        }
        return pd.DataFrame([feature_dict])

    def predict(self, filepath: str):
        X = self._extract_features_from_path(filepath)
        X_scaled = self.scaler.transform(X)
        cluster = self.kmeans.predict(X_scaled)
        X_final = np.column_stack((X_scaled, cluster))
        pred_enc = self.model.predict(X_final)[0]
        return self.le.inverse_transform([pred_enc])[0]
