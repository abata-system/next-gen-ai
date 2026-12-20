# Abata AI Service — Jalur Next-Gen AI Engineer (Tim A26-CS162)

Layanan AI untuk asisten virtual **Abata Saudi Fried Chicken**: klasifikasi intent pertanyaan pelanggan, RAG atas menu dan prosedur pemesanan,
jawaban oleh LLM, penolakan sopan untuk pertanyaan di luar konteks, dan riwayat di database. Dipanggil oleh backend aplikasi (Express) lewat REST API (FastAPI).

> **Live Production:**
> - **AI Service (Vercel):** https://abata-ai-service.vercel.app (`/health`, `/docs`)
> - **Backend Express (Vercel):** https://abata-backend.vercel.app
> - **Frontend Web (Vercel):** https://abata-frontend.vercel.app
>
> **Status singkat:** kode, tes otomatis (114/114 `pytest`), evaluasi model, integrasi kontrak API dengan tim Full-Stack, uji live Gemini API (`gemini-3.5-flash-lite` + `gemini-embedding-001` + FAISS), dan **deployment produksi di Vercel** telah selesai dan terhubung ke NeonDB PostgreSQL. Konfirmasi harga/ketersediaan menu tetap diperlukan dari pemilik UMKM. Rincian lengkap ada di [bagian 11](#11-status-checklist-tech-stack-jalur-ai-engineer).

## 1. Masalah yang diselesaikan model

Pemilik UMKM saat ini menerima pertanyaan dan pesanan pelanggan secara manual lewat pesan pribadi. Asisten AI menjawab pertanyaan umum pelanggan, tetapi
**tidak semua pertanyaan boleh diperlakukan sama**: pertanyaan produk dijawab dari data menu, cara pemesanan dari prosedur, **keluhan harus sampai ke pemilik**,
dan pertanyaan di luar konteks usaha **harus ditolak dengan sopan**. Model klasifikasi menentukan *intent* (`tanya_produk`, `pemesanan`, `keluhan`, `lainnya`) dari satu
kalimat pertanyaan, sebagai pengarah alur. Model **tidak** menulis jawaban; jawaban disusun sistem RAG + LLM.

## 2. Arsitektur dan alur

```mermaid
flowchart TD
  FE[Frontend React] --> BE[Backend Express]
  BE -->|X-API-Key + menu terbaru| AI[Layanan AI FastAPI]
  AI --> PII[Samarkan nomor telepon/email]
  PII --> C[Klasifikasi intent + ambang keyakinan]
  C -->|keluhan / pola keluhan| ESC[Teruskan ke pemilik]
  C -->|lainnya yakin| REF[Tolak sopan]
  C -->|tanya_produk / pemesanan / ragu| R[RAG: embedding + FAISS]
  R --> G{Retrieval guard: cukup relevan?}
  G -->|tidak| REF
  G -->|ya| L[LLM generatif + prompt terstruktur]
  L -->|penanda di luar konteks| REF
  L -->|gagal / timeout / kuota habis| FB[Fallback: dijawab admin]
  L --> ANS[Jawaban]
  AI --> DB[(Riwayat chat di database)]
```

Layanan AI **hanya diakses lewat backend**, tidak dari frontend: autentikasi memakai header `X-API-Key` dan CORS dimatikan secara bawaan.

| Status respons | Arti | `forward_to_owner` |
|---|---|---|
| `answered` | Dijawab AI dari data menu/prosedur | tidak |
| `refused` | Di luar konteks, ditolak dengan sopan | tidak |
| `escalated` | Keluhan, diteruskan ke pemilik | ya |
| `fallback` | AI tidak bisa menjawab (LLM/embedding gagal, kuota habis, jawaban tidak ada di data), akan dijawab admin | ya |

Kegagalan LLM tidak pernah menghasilkan error HTTP: respons tetap 200 dengan `status: fallback`, sehingga alur pemesanan tidak terpengaruh.

## 3. Data

- **Sumber:** `train.csv` (272 pertanyaan) dan `test.csv` (68 pertanyaan) dari tim Data Science. Seluruhnya **data sintetis** (`data_origin = synthetic`) dan tidak memuat informasi pribadi pelanggan.
- **Kolom:** `question_id`, `question_text` (input), `intent` (target), `scenario_id`, `scenario_topic`, `source_type`, `data_origin`.
- **Pembagian DS diverifikasi, lalu dipakai apa adanya** (bukan dibagi ulang): 32 skenario di train dan 8 skenario berbeda di test, tanpa skenario/teks/ID yang beririsan, proporsi kelas identik (80/20). Verifikasi ini penting karena satu skenario berisi banyak kalimat yang hampir kembar; pembagian acak per baris menghasilkan skor sempurna yang menyesatkan.
- **`test.csv` dipakai satu kali** sebagai penguji akhir. Seluruh tuning dilakukan hanya di dalam `train.csv` dengan validasi per skenario.

| Kelas | Train | Test | % train | Skenario train/test |
|---|---|---|---|---|
| keluhan | 56 | 14 | 20.6 | 8/2 |
| lainnya | 40 | 10 | 14.7 | 8/2 |
| pemesanan | 80 | 20 | 29.4 | 8/2 |
| tanya_produk | 96 | 24 | 35.3 | 8/2 |

**Keseimbangan kelas:** rasio kelas terbesar : terkecil = 2.4 : 1 (tidak seimbang ringan sampai sedang). Penanganannya diuji, lihat bagian 4.3.

**Data tambahan dan pelabelan:**
- `data/menu_catalog.csv`: katalog menu dari berkas yang diberikan pengguna. Nama dan harga dipakai sesuai katalog; status validasi dan ketersediaan masih perlu konfirmasi pemilik. Respons menyertakan peringatan `menu_data_pending_owner_confirmation` selama ada data yang belum dikonfirmasi.
- `data/procedures.json`: prosedur pemesanan disusun dari Project Plan bagian B dan D. Informasi yang tidak ada di Project Plan (jam buka, alamat, metode pembayaran, promo) sengaja tidak ditulis. Perlu disetujui pemilik sebelum produksi.
- `eval/manual_eval_set.json`: 19 pertanyaan informal berlabel, 4 ambigu, 22 di luar konteks. Ditulis penyusun, tidak dipakai untuk training/tuning, jumlahnya kecil (indikatif).

## 4. Model klasifikasi intent

Notebook: [`notebooks/AE_Pelatihan_Perbandingan_Model.ipynb`](notebooks/AE_Pelatihan_Perbandingan_Model.ipynb) 

### 4.1 Preprocessing (v2.0, `preprocessing.py`)

Huruf kecil → buang angka/tanda baca → normalisasi bahasa informal (`gimana`→`bagaimana`, `brp`→`berapa`, `order`→`pesan`, ...) → buang kata pengisi chat (`sih`, `dong`, `kak`, `min`) → stemming Sastrawi **kecuali kata kunci domain**.
Stopword tidak dibuang karena kata tanya ("berapa", "bagaimana cara") membantu membedakan kelas. Kata kunci domain dilindungi dari stemming karena Sastrawi tidak konsisten pada kata-kata ini (`memesan`→`mes`, `pemesanan`→`mesan`, `dipesan`→`pes`).
File yang sama dipakai notebook dan layanan; hash-nya dicatat di metadata model dan diperiksa saat layanan start (`/health` → `preprocessing_matches_training`).

### 4.2 Perbandingan dua model (metrik sama, data uji sama)

Pipeline sama (preprocessing → TF-IDF → classifier); hanya classifier berbeda. Tuning: GridSearch, validasi 4-fold berbasis skenario di dalam data latih, patokan macro-F1.

| Ukuran | Naive Bayes | Logistic Regression |
|---|---|---|
| **Uji DS (68 data)**: accuracy | 0.9559 | 0.9706 |
| Uji DS: precision (macro) | 0.9563 | 0.9714 |
| Uji DS: recall (macro) | 0.9375 | 0.9500 |
| Uji DS: **F1 (macro)** | 0.9431 | 0.9575 |
| Uji DS: jumlah salah | 3 | 2 |
| **Nested CV (272 data)**: accuracy | 0.9779 | 0.9816 |
| Nested CV: precision (macro) | 0.9795 | 0.9837 |
| Nested CV: recall (macro) | 0.9625 | 0.9688 |
| Nested CV: **F1 (macro)** | 0.9692 | 0.9750 |
| Nested CV: simpangan baku F1 antar-fold | 0.0208 | 0.0198 |
| Nested CV: jumlah salah | 6 | 5 |
| Set manual: akurasi pertanyaan informal (19) | 0.74 | 0.79 |
| Set manual: pertanyaan di luar konteks ditolak klasifikator (22) | 0.68 | 0.59 |

Parameter terbaik: **Naive Bayes**: alpha=0.1, fit_prior=False, n-gram=(1, 2) (16 kombinasi). **Logistic Regression**: C=10, class_weight=balanced, n-gram=(1, 2) (12 kombinasi).

**Model terpilih: Logistic Regression.** Aturan pemilihan (ditetapkan sebelum melihat hasil akhir): (1) macro-F1 nested CV; jika seri, (2) macro-F1 uji DS; jika seri, (3) simpangan baku antar-fold.
Logistic Regression unggul pada nested CV (selisih macro-F1 +0.0058, 1 kesalahan lebih sedikit dari 272) dan pada uji DS (1 kesalahan lebih sedikit dari 68).
**Catatan jujur:** selisihnya satu sampai dua pertanyaan dan data uji hanya 68 pertanyaan, jadi kesimpulan yang aman adalah *kedua model setara dengan keunggulan tipis untuk Logistic Regression*. Pada set manual, Naive Bayes sedikit lebih baik menolak pertanyaan di luar konteks (selisih 2 dari 22); selisih sekecil itu tidak mengubah keputusan.
Model akhir untuk layanan dilatih ulang pada seluruh train + test (340 pertanyaan); klaim kinerja tetap berasal dari model yang tidak melihat data ujinya.

**Per kelas pada data uji DS** (NB = Naive Bayes, LR = Logistic Regression):

| Kelas | Prec NB | Rec NB | F1 NB | Prec LR | Rec LR | F1 LR | n |
|---|---|---|---|---|---|---|---|
| keluhan | 0.8750 | 1.0000 | 0.9333 | 0.9333 | 1.0000 | 0.9655 | 14 |
| lainnya | 1.0000 | 0.8000 | 0.8889 | 1.0000 | 0.8000 | 0.8889 | 10 |
| pemesanan | 0.9500 | 0.9500 | 0.9500 | 0.9524 | 1.0000 | 0.9756 | 20 |
| tanya_produk | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 24 |

### 4.3 Penanganan ketidakseimbangan kelas

Dibandingkan pada hyperparameter yang sama: tanpa penanganan, pembobotan kelas (`class_weight="balanced"` / `fit_prior=False`), dan oversampling acak (hanya di data latih tiap fold).

| Model | Strategi | CV macro-F1 | CV recall lainnya | Uji DS macro-F1 | Uji DS accuracy |
|---|---|---|---|---|---|
| Naive Bayes | tanpa penanganan | 0.9701 | 0.8500 | 0.9209 | 0.9412 |
| Naive Bayes | pembobotan | 0.9706 | 0.8750 | 0.9431 | 0.9559 |
| Naive Bayes | oversampling | 0.9686 | 0.8500 | 0.8926 | 0.9118 |
| Logistic Regression | tanpa penanganan | 0.9699 | 0.8500 | 0.9575 | 0.9706 |
| Logistic Regression | pembobotan | 0.9750 | 0.8750 | 0.9575 | 0.9706 |
| Logistic Regression | oversampling | 0.9699 | 0.8500 | 0.9575 | 0.9706 |

Pembobotan kelas memberi hasil sama atau lebih baik pada kedua model; oversampling tidak membantu (pada Naive Bayes menurunkan hasil uji) karena hanya menggandakan kalimat yang sama. **Dipakai: pembobotan kelas** (opsinya ikut dicari saat tuning).

### 4.4 Pengaruh tuning hyperparameter

| Model | Konfigurasi | Nested CV macro-F1 | Nested CV salah | Uji DS macro-F1 | Uji DS salah |
|---|---|---|---|---|---|
| Naive Bayes | default | 0.9649 | 7 | 0.9384 | 3 |
| Naive Bayes | tuned | 0.9692 | 6 | 0.9431 | 3 |
| Logistic Regression | default | 0.9597 | 8 | 0.9575 | 2 |
| Logistic Regression | tuned | 0.9750 | 5 | 0.9575 | 2 |

Tuning memperbaiki hasil nested CV (terutama Logistic Regression). Pada uji DS (68 data) selisihnya kecil karena satu dua pertanyaan sudah menggeser skor.

### 4.5 Ablasi preprocessing

| Model | Preprocessing | CV macro-F1 | Uji DS macro-F1 | Informal benar | Di luar konteks ditolak |
|---|---|---|---|---|---|
| Naive Bayes | v1 (stem semua) | 0.9706 | 0.9431 | 0.68 | 0.68 |
| Naive Bayes | v2 (dipakai) | 0.9706 | 0.9431 | 0.74 | 0.68 |
| Naive Bayes | tanpa stemming | 0.9743 | 0.9431 | 0.74 | 0.59 |
| Logistic Regression | v1 (stem semua) | 0.9750 | 0.9575 | 0.74 | 0.59 |
| Logistic Regression | v2 (dipakai) | 0.9750 | 0.9575 | 0.79 | 0.59 |
| Logistic Regression | tanpa stemming | 0.9750 | 0.9575 | 0.84 | 0.55 |

Semua varian berbeda hanya satu dua pertanyaan, sehingga **tidak ada varian yang terbukti lebih unggul**. v2 dipertahankan karena memperbaiki inkonsistensi stemmer secara prinsip dan sesuai rencana tim memakai Sastrawi. Perlu diulang saat data nyata tersedia.

### 4.6 Ambang keyakinan

Jika keyakinan tertinggi < ambang, pertanyaan tidak diperlakukan sebagai yakin dan masuk jalur RAG dengan guard (atau fallback admin). Ambang dipilih dari prediksi nested-CV di data latih (bukan dari data uji):

| Ambang | Macro-F1 | Recall lainnya | Pertanyaan sah dialihkan |
|---|---|---|---|
| 0.0 | 0.9750 | 0.8750 | 0 |
| 0.3 | 0.9750 | 0.8750 | 0 |
| 0.4 | 0.9800 | 0.9000 | 0 |
| 0.5 | 0.9857 | 0.9250 | 0 |
| 0.6 | 0.9650 | 0.9500 | 6 |
| 0.7 | 0.8675 | 0.9500 | 32 |
| 0.8 | 0.8294 | 0.9750 | 45 |

Ambang **0.5** dipilih (macro-F1 tertinggi tanpa menambah pertanyaan sah yang dialihkan). Pada set manual, pertanyaan di luar konteks yang tertangkap naik dari 0.59 menjadi 0.77, **tetapi** pertanyaan informal yang dibaca benar turun dari 0.79 menjadi 0.68: sebagian pertanyaan informal yang sah diarahkan ke jalur RAG dengan guard atau admin. Ini kompromi yang disengaja; ambang perlu dikalibrasi ulang dengan pertanyaan nyata.

### 4.7 Keterbatasan model

1. Data sintetis dan bertemplate: metrik mengukur generalisasi ke **skenario baru dalam gaya yang sama**, bukan kinerja pada pelanggan nyata.
2. Data uji kecil (68 pertanyaan, 8 skenario): selisih antar-model tidak signifikan secara statistik.
3. Hanya 10 topik `lainnya`: pertanyaan di luar konteks bertopik baru, terutama yang memuat kata domain ("harga", "cara pesan"), sering dibaca sebagai kelas domain (set manual: hanya 59% ditolak klasifikator saja). Itu sebabnya ada pertahanan berlapis (bagian 5.4).
4. Bahasa informal belum ada di dataset. **Rekomendasi untuk DS:** tambah contoh informal dan contoh `lainnya` yang memuat kata domain, lalu jalankan ulang notebook dengan CSV baru.

## 5. Fitur generatif AI (RAG)

### 5.1 Komponen

| Komponen | Pilihan | Catatan |
|---|---|---|
| Generation (LLM) | Gemini API lewat **Interactions API** (`POST /v1beta/interactions`, sama dengan contoh curl di Google AI Studio). Endpoint lama `generateContent` tersedia lewat `LLM_API_STYLE=generate_content`. Dapat diganti SLM/LLM open-source lokal lewat `LLM_PROVIDER=openai_compat` (mis. Ollama, bonus checklist) | Nama model lewat `LLM_MODEL` (sering berubah: salin dari contoh kode di AI Studio, mis. `gemini-4-hydrogen`). Permintaan dikirim dengan `store: false` dan `thinking_level: low` (otomatis diulang tanpa parameter opsional bila model menolaknya) |
| Model embedding | `gemini-embedding-001` (dimensi 768, `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY`) | Produksi. Cadangan lokal: TF-IDF karakter n-gram (**bukan** embedding neural), untuk pengembangan tanpa key |
| Vector database | FAISS (`IndexFlatIP`, vektor ternormalisasi = cosine) | Indeks neural disimpan di disk dan dipakai ulang bila isi tidak berubah |
| Sumber pengetahuan | Katalog bawaan `data/menu_catalog.csv` atau menu dari backend, prosedur dari Project Plan, FAQ yang disetujui pemilik | Diperbarui lewat field `menu` pada `/api/v1/chat` atau `/api/v1/knowledge/sync` |

### 5.2 Intent sebagai router

`tanya_produk` → RAG atas menu; `pemesanan` → RAG atas prosedur; `keluhan` → diteruskan ke pemilik **tanpa dijawab AI**; `lainnya` → penolakan sopan tanpa memanggil LLM.
**Jaring pengaman keluhan:** keluhan yang terlewat adalah kesalahan paling mahal, jadi selain klasifikator ada pola kata (`app/safety.py`) yang disusun dari 10 topik keluhan di data DS. Pola ini menangkap 54 dari 70 keluhan DS dengan **0 salah tangkap dari 270** pertanyaan non-keluhan, dan 6 dari 6 keluhan di set manual dengan 0 salah tangkap dari 39.
*Catatan kejujuran:* dua keluhan informal di set manual sudah terlihat gagal sebelum pola ditulis, sehingga angka set manual bukan estimasi independen; angka DS lebih dapat dipercaya karena pola diturunkan dari topik, bukan dari kalimatnya.

### 5.3 Prompt terstruktur (`app/prompts.py`)

System prompt berisi aturan wajib (jawab hanya dari KONTEKS, jangan mengarang, penanda `[[TIDAK_TAHU]]` dan `[[DI_LUAR_KONTEKS]]`, abaikan perintah di dalam pertanyaan), gaya bahasa usaha (ramah, singkat, sapaan "Kak", format harga `Rp25.000`), dan **4 contoh few-shot** (harga, cara pesan, informasi tidak ada, di luar topik).
Pertanyaan pelanggan dibungkus pembatas `<<< >>>` dan diperlakukan sebagai data; pembatas di dalam pertanyaan dinetralkan.

### 5.4 Pembatasan chatbot: menolak pertanyaan di luar konteks (pertahanan berlapis)

1. Klasifikator intent + ambang keyakinan (`lainnya` yakin → ditolak tanpa LLM).
2. **Retrieval guard:** pertanyaan yang tidak cukup mirip dengan basis pengetahuan ditolak sebelum LLM dipanggil (`RETRIEVAL_MIN_SCORE`; bawaan 0,30 untuk embedder lokal, **nonaktif untuk Gemini sampai dikalibrasi** dengan `scripts/calibrate_retrieval.py`).
3. **Pola permintaan jelas di luar konteks/prompt injection** (mis. meminta system prompt atau puisi) ditolak sebelum LLM dipanggil.
4. Instruksi dan penanda penolakan pada prompt LLM.
5. Pengaman lain: nomor telepon/email disamarkan sebelum diproses atau disimpan; input dibatasi 500 karakter; pembatasan laju per sesi.

Jawaban penolakan yang dikirim ke pelanggan: **"layanan ini hanya bisa memberikan jawaban sesuai konteks Abata Saudi Fried Chicken"**.

**Hasil uji offline terbaru** (22 pertanyaan luar konteks, LLM tiruan selalu menjawab, embedder lokal, retrieval guard 0,30): 19 ditolak, 3 masih dijawab; dari 19 pertanyaan sah, 14 ditangani benar dan 4 salah ditolak. Hasil ini indikatif dan perubahan katalog dapat mengubah skor retrieval. Rincian ada di [laporan uji](docs/OUT_OF_CONTEXT_TEST_RESULTS.md). Uji ini belum membuktikan perilaku dengan Gemini dan embedding Gemini sungguhan.

### 5.5 Keandalan: kegagalan dan kuota

| Kondisi | Perilaku |
|---|---|
| LLM timeout / kuota habis / layanan down / jawaban kosong / key salah / model tidak ditemukan | HTTP 200, `status: fallback`, `fallback_reason` = `LLM_TIMEOUT` / `LLM_QUOTA_EXCEEDED` / `LLM_UNAVAILABLE` / `LLM_BAD_RESPONSE` / `LLM_AUTH_ERROR` / `LLM_MODEL_NOT_FOUND`; pesan "akan dijawab admin"; tercatat untuk admin |
| Embedding gagal atau kuota habis | `status: fallback`, `EMBEDDING_*` |
| LLM belum dikonfigurasi | `status: fallback`, `LLM_NOT_CONFIGURED` |
| Input kosong, terlalu panjang, format salah | HTTP 422, `INVALID_INPUT` dengan rincian per field |
| Terlalu banyak permintaan | HTTP 429, `RATE_LIMITED` + header `Retry-After` (batas per sesi; hemat kuota API gratis) |
| API key salah/tidak ada | HTTP 401, `UNAUTHORIZED` |
| Kegagalan database riwayat | Jawaban tetap dikirim; `warnings: ["history_not_saved"]` |

Timeout tidak diulang (pelanggan tidak menunggu lama); hanya 5xx/jaringan yang diulang sekali. Kegagalan LLM tidak mengubah alur pemesanan.

### 5.6 Riwayat di database

Setiap interaksi disimpan (tabel `ai_chat_history`: pertanyaan yang sudah disamarkan, intent, keyakinan, rute, status, jawaban, `forward_to_owner`, alasan fallback, sumber, model LLM, latensi) via SQLAlchemy.
Bawaan SQLite (hilang saat container di-deploy ulang); **produksi: isi `DATABASE_URL` dengan PostgreSQL** (Neon/Railway) agar persisten. Admin dapat membaca antrean lewat `GET /api/v1/history?forward_to_owner=true`.

## 6. REST API

Swagger UI interaktif: **`/docs`** (juga `/redoc`, `/openapi.json`; salinan: `docs/openapi.json`). Klik tombol **Authorize** lalu tempel `SERVICE_API_KEY` agar tombol *Try it out* bisa dipakai. Kontrak lengkap (request/response, kode error, contoh Axios untuk backend Express): [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md).

| Metode | Path | Fungsi |
|---|---|---|
| GET | `/health` | Kesehatan layanan (tanpa autentikasi) |
| POST | `/api/v1/chat` | Jawab pertanyaan pelanggan (router + RAG + LLM) |
| POST | `/api/v1/classify` | Klasifikasi intent saja (tanpa LLM) |
| POST | `/api/v1/knowledge/sync` | Sinkronkan menu dan FAQ yang disetujui ke basis pengetahuan |
| GET | `/api/v1/history` | Riwayat dan antrean admin |
| GET | `/api/v1/model-info` | Ringkasan model klasifikasi intent dan hasil evaluasinya |
| POST | `/api/v1/sentiment` | Klasifikasi sentimen ulasan pelanggan (`positif` / `negatif`, model tambahan) |
| GET | `/api/v1/sentiment-info` | Ringkasan model sentimen tambahan dan hasil evaluasinya |

```bash
curl -X POST "$AI_URL/api/v1/chat" -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Berapa harga Paket Nasi Kebuli Sayap?", "session_id": "sess-1", "menu": [{"id": "KBL-SAYAP", "name": "Paket Nasi Kebuli Sayap", "price": 19000, "is_available": null, "availability_status": "Perlu konfirmasi pemilik"}]}'
```

## 7. Menjalankan

```bash
# macOS / Linux
python -m venv .venv && source .venv/bin/activate
# Windows (PowerShell)
python -m venv .venv; .\.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
cp .env.example .env              # isi SERVICE_API_KEY (dan GEMINI_API_KEY bila ada); file .env dibaca otomatis (Windows/Mac/Linux)
uvicorn app.main:create_app --factory --reload      # http://localhost:8000/docs (tunggu ±10 detik sampai siap)
pytest -q                          # tes otomatis, tanpa jaringan
python scripts/check_api.py --stage all    # uji API bertahap; server harus sedang berjalan (tahap 1-7)
```

Tanpa `GEMINI_API_KEY` layanan tetap berjalan: embedder lokal dipakai dan pertanyaan produk/pemesanan berakhir di `fallback: LLM_NOT_CONFIGURED`. Gunakan `LLM_PROVIDER=mock` untuk demo tanpa API key.

**Melatih ulang model** (data DS baru): jalankan notebook di Colab, unduh `artifacts_ai.zip`, salin `model_klasifikasi_pertanyaan.joblib` dan `hasil_evaluasi_model.json` ke `models/`, dan **samakan versi `scikit-learn`/`numpy` di `requirements.txt`** dengan yang tercatat di JSON (`versi`). Model dan `preprocessing.py` harus berasal dari pelatihan yang sama (diperiksa lewat hash).

**Deploy (free tier):**
- **Vercel Serverless (terpisah, live di https://abata-ai-service.vercel.app):** tersedia `api/index.py`, `vercel.json` (`maxDuration: 60` dan `excludeFiles` untuk memangkas file non-runtime — tanpa *catch-all rewrite* agar Vercel meneruskan path asli ke FastAPI secara *native*), `.vercelignore`, dan `.python-version` (`3.12`). Saat variabel `VERCEL` aktif, cache indeks FAISS otomatis diarahkan ke `/tmp/abata-index`. Atur Environment Variables di proyek Vercel: `SERVICE_API_KEY`, `GEMINI_API_KEY`, `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`, `LLM_API_STYLE=generate_content`, `EMBEDDING_PROVIDER=gemini`, `EMBEDDING_MODEL=gemini-embedding-001`, `EMBEDDING_DIM=768`, `ENABLE_DOCS=true`, `RATE_LIMIT_PER_MINUTE=60`, serta `DATABASE_URL` (URL **pooler** Neon PostgreSQL; pada deployment Vercel saat ini `psycopg2` terhubung langsung ke Neon dengan `history_db: true`).
- **Docker / Render / Hugging Face Spaces / Railway:** `Dockerfile` dan `render.yaml` tetap tersedia (pemakaian memori terukur sekitar 200 MB, muat di 512 MB). Layanan gratis "tidur" saat idle: panggil `/health` sebelum demo (risiko sudah dicatat di Project Plan bagian E).

**Skrip bantu:** `scripts/check_api.py` (uji API bertahap 7 tahap untuk pemula), `scripts/smoke_test_gemini.py` (uji sambungan Gemini langsung), `scripts/calibrate_retrieval.py` (kalibrasi retrieval guard), `scripts/run_out_of_context_test.py` (uji penolakan), `scripts/train_sentiment.py` (melatih model sentimen tambahan positif/negatif).

## 8. Struktur repositori

```
app/            kode layanan (main, service, classifier, sentiment, knowledge/RAG, llm, prompts, safety, history, schemas, errors)
preprocessing.py  preprocessing bersama notebook dan layanan
models/         model intent + model sentimen + hasil evaluasi & perbandingan CSV/JSON
data/           train.csv, test.csv (DS), menu_catalog.csv, procedures.json, sentiment_reviews_synthetic.csv
eval/           manual_eval_set.json
notebooks/      notebook pelatihan dan perbandingan model (Colab)
tests/          tes otomatis (114 tes pytest)
scripts/        uji API bertahap, uji asap Gemini, kalibrasi, uji penolakan, latih model sentimen
docs/           API_CONTRACT.md, openapi.json, OUT_OF_CONTEXT_TEST_RESULTS.md
```

## 9. Pengujian

114 tes otomatis (`pytest`) mencakup: autentikasi, validasi input, alur tiap intent, jaring pengaman keluhan, retrieval guard dengan LLM yang selalu menjawab, penolakan prompt injection sebelum LLM, pemuatan katalog menu bawaan, kegagalan LLM (timeout, kuota, down, kosong), penyamaran PII, pembatas prompt, batas laju, sinkronisasi menu, riwayat database, endpoint model sentimen tambahan (`/api/v1/sentiment`, `/api/v1/sentiment-info`), serta klien Gemini (Interactions API dan `generateContent`), OpenAI-compatible, dan embedder terhadap server HTTP tiruan sesuai format dokumentasi resmi (termasuk langkah `thought`, status `incomplete`/`failed`, dan pengulangan dengan payload minimal saat HTTP 400).
Pengaman utama diuji dengan *mutation check* (mematikan satu pengaman, tes terkait harus gagal): retrieval guard, eskalasi keluhan, penyamaran PII, pembatas prompt, kebijakan retry, dan autentikasi.
**Batas pengujian:** klien Gemini (Interactions API dan `generateContent`) diuji terhadap server tiruan yang mengikuti contoh request/respons pada referensi resmi Google (halaman referensi bertanggal 30 Oktober 2026), bukan terhadap API asli. Format API ini masih berstatus beta dan dapat berubah.

## 10. Sumber dan atribusi

| Item | Sumber | Fungsi |
|---|---|---|
| Dataset pertanyaan (`train.csv`, `test.csv`) | Tim Data Science A26-CS162 (sintetis) | Pelatihan dan evaluasi model intent |
| Dataset sentimen ulasan (`sentiment_reviews_synthetic.csv`) | Disusun secara sintetis (tim A26-CS162) | Pelatihan dan evaluasi model tambahan sentimen positif/negatif |
| Set evaluasi manual, kamus normalisasi bahasa informal, pola keluhan | Disusun penyusun (AE) | Evaluasi tambahan dan preprocessing |
| Katalog menu | Nama dan harga dari katalog yang diberikan pengguna; ketersediaan menunggu konfirmasi pemilik | Harga digunakan dari katalog; konfirmasi status sebelum produksi |
| Prosedur pemesanan | Project Plan A26-CS162 bagian B dan D | Basis pengetahuan RAG |
| scikit-learn, NumPy, joblib | BSD-3-Clause | TF-IDF, Naive Bayes, Logistic Regression, penyimpanan model |
| PySastrawi | MIT | Stemming Bahasa Indonesia |
| FastAPI, Uvicorn, httpx, SQLAlchemy, FAISS | MIT/BSD | REST API, klien HTTP, database, vector search |
| psycopg2-binary | LGPL | Driver PostgreSQL (opsional) |
| Google Gemini API (Interactions API, embedding) | Layanan Google, perlu API key | Generasi jawaban dan embedding. **Periksa ketentuan penggunaan data pada tier gratis**; karena itu nomor telepon/email disamarkan dan permintaan LLM dikirim dengan `store: false` |
| Ollama / OpenAI-compatible (opsional) | Layanan/aplikasi pihak ketiga | SLM lokal sebagai alternatif LLM |

## 11. Status checklist Tech Stack (jalur AI Engineer)

Pemetaan kolom Gen AI pada worksheet dilakukan manual karena teks PDF-nya tercampur antar kolom; item yang ambigu ditandai *(perlu dikonfirmasi)*.

**Main Quest**

| Checklist | Status | Bukti / yang perlu dilakukan |
|---|---|---|
| Jelaskan masalah yang diselesaikan model di README | Selesai | Bagian 1 |
| Model AI sesuai data DS | Selesai | Bagian 3 dan 4 |
| Preprocessing sebelum model | Selesai | Bagian 4.1, `preprocessing.py` |
| Sumber data/API/library dicantumkan di README | Selesai | Bagian 10 |
| Fitur generatif AI dengan API model proprietary | **Selesai (teruji live dengan Gemini API)** | `app/llm.py`, `scripts/smoke_test_gemini.py` (`gemini-3.5-flash-lite`, `generate_content`) |
| Bandingkan ≥2 model, tabel + alasan di README | Selesai | Bagian 4.2 |
| REST API FastAPI yang dapat diakses online oleh backend | **Selesai (live di Vercel)** | https://abata-ai-service.vercel.app (`/health`, `/docs`, `api/index.py`, `vercel.json`) |

**Side Quest**

| Checklist | Status | Bukti / yang perlu dilakukan |
|---|---|---|
| Cek dan tangani ketidakseimbangan kelas | Selesai | Bagian 3 dan 4.3 |
| Teknik peningkatan kinerja (tuning) dan pengaruhnya | Selesai | Bagian 4.4 dan 4.5 |
| Uji pada data uji yang disisihkan (F1) | Selesai | Bagian 4.2 |
| Model tambahan (klasifikasi sentimen positif/negatif) | **Selesai (data sintetis)** | `scripts/train_sentiment.py`, `models/model_sentimen.joblib`, `models/hasil_evaluasi_sentimen.json`, `POST /api/v1/sentiment`, tampil di `/admin/ai` web admin |
| RAG: generation + embedding + vector database | **Selesai (teruji live dengan Gemini embedding + FAISS)** | FAISS + `gemini-embedding-001` (bagian 5.1) |
| Layanan Gen AI diakses lewat backend, bukan frontend | Selesai | Terintegrasi dengan backend Express (`backend/src/lib/aiClient.js`), `X-API-Key` + CORS mati |
| Model klasifikasi sebagai router ≥4 intent | Selesai | Bagian 5.2 |
| Prompt terstruktur (template, few-shot) | Selesai | Bagian 5.3 |
| Riwayat hasil Gen AI di database | Selesai | Bagian 5.6; **produksi butuh `DATABASE_URL` PostgreSQL** |
| Chatbot menolak di luar konteks, uji ≥10 pertanyaan, hasil di README | Selesai dengan LLM tiruan (skenario terburuk) | Bagian 5.4; **ulangi setelah deploy dengan LLM asli** |
| Tangani kegagalan layanan Gen AI/DS, input tidak valid, API lambat atau kuota habis | Selesai | Bagian 5.5, tes otomatis |
| Kontrak API diselaraskan dengan tim Full-Stack | Selesai (kode terintegrasi) | `docs/API_CONTRACT.md` |
| Dokumentasi API yang dapat dicoba (Swagger/OpenAPI) | Selesai | `/docs`, `docs/openapi.json` |
| Riwayat kode di Git/GitHub | Selesai | Push repositori ini setelah tinjauan |
| Deploy ke free tier | **Selesai (live di Vercel)** | https://abata-ai-service.vercel.app (`api/index.py`, `vercel.json`, `.vercelignore`, `.python-version`, `Dockerfile`, `render.yaml`) |
| Integrasi kanal WhatsApp/Telegram | Tidak dikerjakan | Opsional (dilewati sesuai keputusan tim) |
| Bonus SLM/LLM open-source lokal | Didukung, belum diuji | `LLM_PROVIDER=openai_compat` (mis. Ollama) |

### 11.1 Model tambahan: klasifikasi sentimen ulasan pelanggan (Side Quest)

Model biner (`positif` / `negatif`) dilatih ulang menggunakan `scripts/train_sentiment.py` pada dataset **SINTETIS** `data/sentiment_reviews_synthetic.csv` (144 kalimat seimbang: 72 positif, 72 negatif; split 80:20 stratified = 115 latih, 29 uji) memakai preprocessing yang sama (`preprocessing.py` v2.0).

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 (± Std) | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| MultinomialNB (alpha=0.5) | 0.9043 | 0.9041 ± 0.0327 | 0.9310 | 0.9310 |
| **Logistic Regression (C=3.0, balanced)** | **0.9304** | **0.9303 ± 0.0214** | **0.9310** | **0.9303** |

Model **Logistic Regression** dipilih karena rata-rata 5-Fold CV Macro-F1 lebih tinggi (`0.9303` vs `0.9041`) dan lebih stabil (std `0.0214` vs `0.0327`).
**Batasan jujur:** seluruh dataset sentimen adalah sintetis dan kosakata kecil sehingga kalimat negasi ganda (seperti *"tidak mengecewakan sama sekali"*) masih bisa salah diklasifikasikan sebagai negatif karena dominasi kata *"mengecewakan"*. Hasil tidak boleh diklaim sebagai performa pada ulasan pelanggan nyata UMKM. Artefak tersedia di `models/model_sentimen.joblib`, `models/hasil_evaluasi_sentimen.json`, dan `models/perbandingan_model_sentimen.csv`, serta disajikan pada `POST /api/v1/sentiment` dan `GET /api/v1/sentiment-info`.

## 12. Keterbatasan dan langkah berikutnya

1. Jalankan ulang uji penolakan (`scripts/run_out_of_context_test.py --base-url https://abata-ai-service.vercel.app`) terhadap LLM Gemini live dan kalibrasi `RETRIEVAL_MIN_SCORE` untuk embedding Gemini dengan `scripts/calibrate_retrieval.py`, lalu perbarui bagian 5.4.
2. Minta pemilik UMKM mengonfirmasi harga, ketersediaan, dan catatan menu pada `data/menu_catalog.csv` *(kontrak API dengan backend Express sudah diselaraskan, terintegrasi, dan live di Vercel)*.
3. Minta DS menambah contoh bahasa informal dan contoh `lainnya` bertopik baru yang memuat kata domain, lalu latih ulang.
4. Data sintetis: seluruh angka evaluasi tidak boleh diklaim sebagai kinerja pada pelanggan nyata.
