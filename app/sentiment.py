"""Pemuat dan pemakai model tambahan klasifikasi sentimen ulasan pelanggan (positif/negatif)."""
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib

from .config import BASE_DIR

log = logging.getLogger("ai-service.sentiment")


@dataclass
class SentimentResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]


class SentimentAnalyzer:
    def __init__(self, model_path: Path, info_path: Path):
        root = str(BASE_DIR)
        if root not in sys.path:
            sys.path.insert(0, root)
        self.model = joblib.load(model_path)
        self.labels = [str(c) for c in self.model.classes_]
        self.info: dict = {}
        if Path(info_path).exists():
            self.info = json.loads(Path(info_path).read_text(encoding="utf-8"))
        self.preprocessing_matches_training = self._check_preprocessing()

    def _check_preprocessing(self) -> Optional[bool]:
        expected = self.info.get("preprocessing_sha256")
        if not expected:
            return None
        raw = (BASE_DIR / "preprocessing.py").read_bytes()
        actual = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        return actual == expected

    def predict(self, text: str) -> SentimentResult:
        proba = self.model.predict_proba([text])[0]
        i = int(proba.argmax())
        return SentimentResult(
            label=self.labels[i],
            confidence=round(float(proba[i]), 4),
            probabilities={label: round(float(p), 4) for label, p in zip(self.labels, proba)},
        )

    def summary(self) -> dict:
        i = self.info
        return {
            "model_terpilih": i.get("model_terpilih"),
            "kelas": self.labels,
            "data_origin": i.get("data_origin", "synthetic"),
            "preprocessing_matches_training": self.preprocessing_matches_training,
            "evaluasi_test_split": i.get("evaluasi_test_split"),
            "evaluasi_cv_5fold": i.get("evaluasi_cv_5fold"),
            "jumlah_data": i.get("jumlah_data"),
            "catatan": i.get("catatan"),
        }
