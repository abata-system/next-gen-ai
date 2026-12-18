#!/usr/bin/env python3
"""Kalibrasi RETRIEVAL_MIN_SCORE (retrieval guard).

Menghitung skor retrieval tertinggi untuk pertanyaan DALAM konteks (tanya_produk/pemesanan dari data uji DS + set manual informal)
dan DI LUAR konteks (lainnya dari data uji DS + set manual), memakai embedder yang dikonfigurasi (EMBEDDING_PROVIDER).
Jalankan ulang setelah mengganti embedder (mis. ke Gemini) atau setelah menu asli dimuat:

    python scripts/calibrate_retrieval.py            # memakai konfigurasi dari environment
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import Settings  # noqa: E402
from app.knowledge import KnowledgeBase, build_embedder  # noqa: E402


def main():
    s = Settings.from_env()
    kb = KnowledgeBase(build_embedder(s), Path("/tmp/kb_calibrate"))
    kb.ensure(None)
    ev = json.loads((ROOT / "eval" / "manual_eval_set.json").read_text(encoding="utf-8"))
    test = pd.read_csv(ROOT / "data" / "test.csv")

    pos = [x["q"] for x in ev["in_domain"] if x["label"] in ("tanya_produk", "pemesanan")] + \
          test[test.intent.isin(["tanya_produk", "pemesanan"])].question_text.tolist()
    neg = [x["q"] for x in ev["out_of_context"]] + test[test.intent == "lainnya"].question_text.tolist()
    score = lambda q: kb.search(q, 1)[0].score
    sp, sn = np.array([score(q) for q in pos]), np.array([score(q) for q in neg])

    print(f"Embedder: {kb.embedder.name} | menu dummy: {kb.is_dummy}")
    print(f"Dalam konteks (n={len(sp)}): min {sp.min():.3f} | p10 {np.percentile(sp, 10):.3f} | median {np.median(sp):.3f}")
    print(f"Di luar konteks (n={len(sn)}): median {np.median(sn):.3f} | p90 {np.percentile(sn, 90):.3f} | max {sn.max():.3f}")
    best = None
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        tpr, tnr = (sp >= t).mean(), (sn < t).mean()          # dalam konteks lolos, di luar konteks tertolak
        bal = (tpr + tnr) / 2
        if best is None or bal > best[1] + 1e-9:
            best = (t, bal, tpr, tnr)
    print("\nambang | dalam konteks lolos | di luar konteks tertolak")
    for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
        print(f"{t:6.2f} | {(sp >= t).mean():19.3f} | {(sn < t).mean():24.3f}")
    gap = sp.min() - sn.max()
    print(f"\nSaran RETRIEVAL_MIN_SCORE = {best[0]:.2f} (akurasi seimbang {best[1]:.3f}; lolos {best[2]:.3f}, tertolak {best[3]:.3f})")
    print("Rentang terpisah sempurna" if gap > 0 else "Rentang tumpang tindih: pilih ambang konservatif (lebih rendah) agar pelanggan sah tidak tertolak, "
          "dan andalkan lapisan LLM untuk sisanya.")


if __name__ == "__main__":
    main()
