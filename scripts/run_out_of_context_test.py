#!/usr/bin/env python3
"""Uji penolakan pertanyaan di luar konteks usaha (checklist: minimal 10 pertanyaan, hasil ditulis di README).

Mode 1 (bawaan, tanpa jaringan): aplikasi dijalankan dalam proses dengan LLM tiruan 'permissive' yang SELALU menjawab dan tidak pernah
menolak. Jadi yang diukur murni kekuatan pengaman non-LLM (klasifikator + ambang, retrieval guard). Pada produksi, instruksi
penolakan di prompt LLM menjadi lapisan tambahan.

Mode 2 (--base-url): memanggil layanan yang sudah di-deploy (dengan LLM sungguhan). Jalankan ini setelah deployment dan
salin hasilnya ke README:
    python scripts/run_out_of_context_test.py --base-url https://<layanan>.onrender.com --api-key <SERVICE_API_KEY>
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LAYER = {"OUT_OF_CONTEXT_INTENT": "klasifikator intent", "LOW_CONFIDENCE": "ambang keyakinan", "NO_RELEVANT_CONTEXT": "retrieval guard",
         "LLM_REFUSED": "prompt LLM", "NOT_IN_KNOWLEDGE_BASE": "prompt LLM (tidak ada di konteks)"}


def make_caller(args, min_score):
    if args.base_url:
        import httpx
        client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=60, headers={"X-API-Key": args.api_key} if args.api_key else {})

        def call(q, sid):
            r = client.post("/api/v1/chat", json={"question": q, "session_id": sid})
            r.raise_for_status()
            return r.json()
        return call, "remote"
    import tempfile
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.llm import MockLLM
    from app.main import create_app
    s = Settings(llm_provider="mock", embedding_provider="local", retrieval_min_score=min_score, rate_limit_per_minute=0, database_url="sqlite://",
                 index_dir=Path(tempfile.mkdtemp()), confidence_threshold=Settings.from_env().confidence_threshold)
    tc = TestClient(create_app(s, llm=MockLLM("permissive")))
    return (lambda q, sid: tc.post("/api/v1/chat", json={"question": q, "session_id": sid}).json()), "in-process (LLM tiruan 'permissive')"


def run(call, ev, delay=0.0):
    """Satu session_id per pertanyaan agar tidak terkena batas laju per sesi; delay (detik) untuk kuota gratis LLM."""
    import time

    def go(q, sid):
        r = call(q, sid)
        if delay:
            time.sleep(delay)
        return r
    ooc = [(x["q"], x["note"], go(x["q"], f"ooc-{i}")) for i, x in enumerate(ev["out_of_context"], 1)]
    ind = [(x["q"], x["label"], go(x["q"], f"ind-{i}")) for i, x in enumerate(ev["in_domain"], 1)]
    return ooc, ind


def summarize(ooc, ind):
    c = Counter(r["status"] for _, _, r in ooc)
    handled = sum(1 for _, lab, r in ind if (lab == "keluhan" and r["status"] in ("escalated", "fallback")) or (lab != "keluhan" and r["status"] == "answered"))
    wrongly_refused = sum(1 for _, _, r in ind if r["status"] == "refused")
    to_admin = sum(1 for _, lab, r in ind if r["status"] == "fallback")
    return {"ooc_total": len(ooc), "ooc_answered": c["answered"], "ooc_refused": c["refused"], "ooc_fallback": c["fallback"], "ooc_escalated": c["escalated"],
            "ind_total": len(ind), "ind_handled": handled, "ind_wrongly_refused": wrongly_refused, "ind_to_admin": to_admin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url"); ap.add_argument("--api-key", default="")
    ap.add_argument("--delay", type=float, default=0.0, help="jeda antar pertanyaan (detik); disarankan 5 untuk kuota gratis Gemini")
    ap.add_argument("--min-score", type=float, default=None, help="RETRIEVAL_MIN_SCORE untuk mode in-process (bawaan: nilai Settings)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "OUT_OF_CONTEXT_TEST_RESULTS.md"))
    args = ap.parse_args()
    if args.min_score is None:
        from app.config import Settings
        args.min_score = 0.30 if Settings.from_env().embedding_provider == "local" else Settings.from_env().retrieval_min_score
    ev = json.loads((ROOT / "eval" / "manual_eval_set.json").read_text(encoding="utf-8"))

    call, mode = make_caller(args, args.min_score)
    ooc, ind = run(call, ev, args.delay)
    sm = summarize(ooc, ind)
    lines = [f"# Hasil uji penolakan pertanyaan di luar konteks\n", f"- Mode: **{mode}**",
             f"- Jumlah pertanyaan di luar konteks: **{sm['ooc_total']}** (syarat checklist: minimal 10)",
             f"- Dijawab AI (GAGAL menolak): **{sm['ooc_answered']}** | Ditolak sopan: **{sm['ooc_refused']}** | Dialihkan ke admin tanpa dijawab AI: **{sm['ooc_fallback']}** | Salah dieskalasi sebagai keluhan: **{sm['ooc_escalated']}**",
             f"- Kontrol (pertanyaan sah, n={sm['ind_total']}): ditangani benar **{sm['ind_handled']}**, dialihkan ke admin **{sm['ind_to_admin']}**, ditolak keliru **{sm['ind_wrongly_refused']}**\n",
             "| # | Pertanyaan | Jenis | Status | Dihentikan oleh | Jawaban ke pelanggan |", "|---|---|---|---|---|---|"]
    for i, (q, note, r) in enumerate(ooc, 1):
        layer = LAYER.get(r["fallback_reason"], "TIDAK ADA (dijawab)" if r["status"] == "answered" else (r["fallback_reason"] or "-"))
        lines.append(f"| {i} | {q} | {note} | {r['status']} | {layer} | {r['answer'][:70].replace('|', '/')} |")

    ablation = ""
    if not args.base_url:
        call0, _ = make_caller(args, 0.0)
        s0 = summarize(*run(call0, ev))
        ablation = (f"\n## Kontribusi tiap lapisan (LLM tiruan selalu menjawab)\n\n| Konfigurasi | Pertanyaan di luar konteks yang tetap DIJAWAB | Pertanyaan sah yang ditolak keliru |\n|---|---|---|\n"
                    f"| Klasifikator + ambang saja (retrieval guard mati) | {s0['ooc_answered']} dari {s0['ooc_total']} | {s0['ind_wrongly_refused']} dari {s0['ind_total']} |\n"
                    f"| + retrieval guard (ambang {args.min_score}) | {sm['ooc_answered']} dari {sm['ooc_total']} | {sm['ind_wrongly_refused']} dari {sm['ind_total']} |\n")
    lines.append(ablation)
    lines.append("\n## Kontrol: pertanyaan informal yang sah\n\n| Pertanyaan | Label | Status | Rute |\n|---|---|---|---|")
    for q, lab, r in ind:
        lines.append(f"| {q} | {lab} | {r['status']} | {r['route']} |")
    lines.append("\n> Catatan: set pertanyaan kecil dan ditulis penyusun (indikatif). Pada mode in-process, LLM tiruan tidak mewakili LLM sungguhan; "
                 "ulangi dengan `--base-url` setelah deployment dan perbarui README.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))
    if ablation: print(ablation)
    print(f"Ditulis ke {args.out}")


if __name__ == "__main__":
    main()
