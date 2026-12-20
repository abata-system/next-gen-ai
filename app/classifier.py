"""Pemuat dan pemakai model klasifikasi intent (hasil notebook)."""
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib

from .config import BASE_DIR

log = logging.getLogger("ai-service.classifier")
INTENTS = ("tanya_produk", "pemesanan", "keluhan", "lainnya")


@dataclass
class IntentResult:
    label: str                 # kelas prediksi model
    confidence: float
    final_label: str           # 'lainnya' jika confidence < threshold
    threshold: float
    low_confidence: bool
    probabilities: Dict[str, float]


class IntentClassifier:
    def __init__(self, model_path: Path, info_path: Path, threshold: float):
        # `preprocessing` harus bisa diimpor sebagai modul tingkat atas (model menyimpan referensi ke sana).
        root = str(BASE_DIR)
        if root not in sys.path:
            sys.path.insert(0, root)
        self.threshold = float(threshold)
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
        # Normalisasi CRLF -> LF agar hash konsisten lintas OS (Windows/Linux/macOS)
        actual = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            log.warning("preprocessing.py BERBEDA dari versi saat model dilatih: prediksi bisa tidak konsisten. "
                        "Latih ulang model atau kembalikan preprocessing.py.")
        return actual == expected

    def predict(self, text: str) -> IntentResult:
        proba = self.model.predict_proba([text])[0]
        i = int(proba.argmax())
        label, conf = self.labels[i], float(proba[i])
        low = conf < self.threshold
        return IntentResult(label=label, confidence=round(conf, 4), final_label="lainnya" if low else label,
                            threshold=self.threshold, low_confidence=low,
                            probabilities={l: round(float(p), 4) for l, p in zip(self.labels, proba)})

    def summary(self) -> dict:
        """Ringkasan untuk /api/v1/model-info (dibaca dari hasil_evaluasi_model.json)."""
        i = self.info
        chosen = i.get("model_terpilih")
        return {
            "model_terpilih": chosen, "kelas": self.labels, "ambang_keyakinan": self.threshold,
            "preprocessing_version": i.get("preprocessing_version"),
            "preprocessing_matches_training": self.preprocessing_matches_training,
            "evaluasi_uji_ds": (i.get("evaluasi_uji_ds") or {}).get(chosen),
            "evaluasi_nested_cv": (i.get("evaluasi_nested_cv") or {}).get(chosen),
            "parameter_terbaik": (i.get("tuning") or {}).get(chosen, {}).get("parameter_terbaik"),
            "dilatih_pada": (i.get("model_akhir") or {}).get("dilatih_pada"),
            "catatan": i.get("catatan"),
        }
