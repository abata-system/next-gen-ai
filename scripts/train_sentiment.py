"""Pelatihan dan evaluasi model tambahan: klasifikasi sentimen ulasan/umpan balik pelanggan (positif vs negatif).

Seluruh data pada data/sentiment_reviews_synthetic.csv bersifat SINTETIS (bukan ulasan pelanggan nyata UMKM).
Jalankan dari folder ai-engineer:
    python scripts/train_sentiment.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing import PREPROCESSING_VERSION, preprocess_text  # noqa: E402

DATA_PATH = ROOT / "data" / "sentiment_reviews_synthetic.csv"
MODELS_DIR = ROOT / "models"


def load_dataset():
    with DATA_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    texts = [r["review_text"].strip() for r in rows]
    labels = [r["sentiment"].strip() for r in rows]
    groups = [r["topic"].strip() for r in rows]
    return texts, labels, groups


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision_macro": round(float(precision_score(y_test, pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4),
        "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }


def main():
    texts, labels, groups = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    candidates = {
        "naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}
    test_scores = {}
    rows = []

    for name, pipe in candidates.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"])
        cv_scores[name] = {
            "accuracy": round(float(res["test_accuracy"].mean()), 4),
            "precision_macro": round(float(res["test_precision_macro"].mean()), 4),
            "recall_macro": round(float(res["test_recall_macro"].mean()), 4),
            "f1_macro": round(float(res["test_f1_macro"].mean()), 4),
            "f1_macro_std": round(float(res["test_f1_macro"].std()), 4),
        }
        pipe.fit(X_train, y_train)
        ts = evaluate(pipe, X_test, y_test)
        test_scores[name] = {k: v for k, v in ts.items() if k != "report"}
        rows.append({
            "model": name,
            "cv_accuracy": cv_scores[name]["accuracy"],
            "cv_f1_macro": cv_scores[name]["f1_macro"],
            "cv_f1_std": cv_scores[name]["f1_macro_std"],
            "test_accuracy": test_scores[name]["accuracy"],
            "test_precision_macro": test_scores[name]["precision_macro"],
            "test_recall_macro": test_scores[name]["recall_macro"],
            "test_f1_macro": test_scores[name]["f1_macro"],
        })

    # Pilih berdasarkan CV macro-F1 -> test macro-F1 -> std terkecil
    chosen = max(
        candidates.keys(),
        key=lambda n: (cv_scores[n]["f1_macro"], test_scores[n]["f1_macro"], -cv_scores[n]["f1_macro_std"]),
    )

    # Latih ulang model terpilih pada seluruh dataset sintetis untuk serving API
    final_model = candidates[chosen]
    final_model.fit(texts, labels)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "model_sentimen.joblib"
    joblib.dump(final_model, model_path)

    raw_prep = (ROOT / "preprocessing.py").read_bytes()
    prep_hash = hashlib.sha256(raw_prep.replace(b"\r\n", b"\n")).hexdigest()
    meta = {
        "model_terpilih": chosen,
        "kelas": [str(c) for c in final_model.classes_],
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_sha256": prep_hash,
        "versi": {"scikit_learn": sklearn.__version__, "numpy": np.__version__},
        "data_origin": "synthetic",
        "dataset": "data/sentiment_reviews_synthetic.csv",
        "jumlah_data": {"total": len(texts), "train": len(X_train), "test": len(X_test)},
        "distribusi_kelas": {
            "positif": sum(1 for y in labels if y == "positif"),
            "negatif": sum(1 for y in labels if y == "negatif"),
        },
        "split_strategy": "stratified 80:20 (random_state=42) across 12 balanced topics per class",
        "evaluasi_cv_5fold": cv_scores,
        "evaluasi_test_split": test_scores,
        "catatan": (
            "Model tambahan (Side Quest) untuk klasifikasi sentimen ulasan/umpan balik pelanggan "
            "(positif/negatif). Seluruh data latih dan uji adalah SINTETIS; "
            "hasil bukan gambaran performa pada ulasan pelanggan nyata UMKM."
        ),
    }
    (MODELS_DIR / "hasil_evaluasi_sentimen.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (MODELS_DIR / "perbandingan_model_sentimen.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== Perbandingan Model Sentimen (Dataset Sintetis) ===")
    for r in rows:
        print(r)
    print(f"Model terpilih: {chosen} -> disimpan ke {model_path}")


if __name__ == "__main__":
    main()
