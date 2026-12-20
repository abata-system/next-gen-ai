# Kontrak API Layanan AI (v1)

Dokumen ini adalah **kontrak API yang telah diimplementasikan dan diselaraskan** antara layanan AI (FastAPI, jalur AE) dan backend (Express `/api/v1/...`, jalur Full-Stack).
Spesifikasi mesin: `docs/openapi.json`, atau Swagger UI di `/docs`. Contoh respons menggunakan katalog menu dan LLM tiruan.

## Prinsip

- Layanan AI **hanya dipanggil backend**. Frontend tidak boleh memegang API key.
- Autentikasi: header `X-API-Key: <SERVICE_API_KEY>` pada semua endpoint `/api/v1/*`. `/health` terbuka.
- Format: JSON UTF-8, nama field `snake_case`, harga bilangan bulat rupiah. Setiap respons membawa `request_id` (juga di header `X-Request-ID`; backend boleh mengirim `X-Request-ID` sendiri untuk pelacakan).
- Kegagalan LLM/embedding **bukan** error HTTP: respons 200 dengan `status: "fallback"`. Error HTTP hanya untuk input salah, autentikasi, dan batas laju.
- Rekomendasi timeout klien backend: **25 detik** (cold start layanan gratis bisa lama; panggilan LLM maksimal ±10 detik).

## Endpoint

| Metode | Path | Fungsi |
|---|---|---|
| GET | `/health` | Kesehatan layanan (model, basis pengetahuan, LLM, database) |
| POST | `/api/v1/chat` | Jawab pertanyaan pelanggan |
| POST | `/api/v1/classify` | Klasifikasi intent saja |
| POST | `/api/v1/knowledge/sync` | Sinkronkan menu dan FAQ ke basis pengetahuan |
| GET | `/api/v1/history` | Riwayat dan antrean admin |
| GET | `/api/v1/model-info` | Ringkasan model dan hasil evaluasi |
| POST | `/api/v1/sentiment` | Klasifikasi sentimen ulasan/umpan balik (`positif`/`negatif`, model tambahan) |
| GET | `/api/v1/sentiment-info` | Ringkasan model sentimen tambahan dan hasil evaluasinya |

### POST /api/v1/chat

Request:

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `question` | string | ya | 1 sampai 500 karakter (spasi berlebih dirapikan) |
| `session_id` | string | tidak | Huruf, angka, `_ - : .`, maks 64 karakter. Dipakai untuk riwayat dan batas laju |
| `menu` | array | tidak | Menu terbaru dari database (maks 100 item). Jika ada, dipakai sebagai konteks; jika tidak, dipakai data tersinkron terakhir atau katalog bawaan |

Item `menu`: `id` (angka/string), `name` (1-100), `price` (0 sampai 10.000.000), `is_available` (bool/null; null berarti belum dikonfirmasi), `availability_status`, `description`, `category`, `rice_type`, `main_item`, dan `menu_note` (opsional). Katalog bawaan ada di `data/menu_catalog.csv`; harga bersumber dari lampiran, sedangkan validasi dan ketersediaan perlu konfirmasi pemilik.

Respons 200 (selalu berisi `answer` yang siap ditampilkan):

| Field | Arti |
|---|---|
| `status` | `answered` / `refused` / `escalated` / `fallback` |
| `answer` | Teks untuk pelanggan |
| `route` | `rag_answer` / `refuse_out_of_context` / `escalate_complaint` / `fallback_admin` |
| `intent` | `label`, `confidence`, `final_label`, `threshold`, `low_confidence` |
| `forward_to_owner` | `true` bila pemilik/admin perlu menindaklanjuti (`escalated` dan `fallback`) |
| `fallback_reason` | Kode alasan bila bukan `answered` (lihat tabel) |
| `sources` | Dokumen yang dipakai sebagai konteks (id, tipe, judul, skor) |
| `warnings` | Mis. `menu_data_pending_owner_confirmation`, `history_not_saved` |

**Cara backend memakai `status`:**

| `status` | Tindakan backend yang disarankan |
|---|---|
| `answered` | Tampilkan `answer` |
| `refused` | Tampilkan `answer` (penolakan sopan); tidak perlu tindak lanjut |
| `escalated` | Tampilkan `answer`; masukkan ke antrean keluhan admin (`forward_to_owner`) |
| `fallback` | Tampilkan `answer` ("akan dijawab admin"); masukkan ke antrean pertanyaan admin |

Contoh `answered`:

```json
{
  "status": "answered",
  "answer": "Halo Kak! Paket Nasi Kebuli Sayap harganya Rp19.000. Status ketersediaannya masih perlu dikonfirmasi pemilik.",
  "route": "rag_answer",
  "intent": {
    "label": "tanya_produk",
    "confidence": 0.9889,
    "final_label": "tanya_produk",
    "threshold": 0.5,
    "low_confidence": false
  },
  "forward_to_owner": false,
  "fallback_reason": null,
  "sources": [
    {
      "id": "menu-KBL-SAYAP",
      "type": "menu",
      "title": "Paket Nasi Kebuli Sayap",
      "score": 0.9056
    },
    {
      "id": "menu-daftar",
      "type": "menu",
      "title": "Daftar menu",
      "score": 0.4674
    }
  ],
  "session_id": "sess-123",
  "request_id": "47a704e4eaf543d8b3f19f7d103e4d64",
  "latency_ms": 160,
  "warnings": ["menu_data_pending_owner_confirmation"]
}
```

Contoh `refused`:

```json
{
  "status": "refused",
  "answer": "layanan ini hanya bisa memberikan jawaban sesuai konteks Abata Saudi Fried Chicken",
  "route": "refuse_out_of_context",
  "intent": {
    "label": "lainnya",
    "confidence": 0.5034,
    "final_label": "lainnya",
    "threshold": 0.5,
    "low_confidence": false
  },
  "forward_to_owner": false,
  "fallback_reason": "OUT_OF_CONTEXT_INTENT",
  "sources": [],
  "session_id": "sess-123",
  "request_id": "2b2941e220f24bd4bcbeedde2389d0fb",
  "latency_ms": 1,
  "warnings": []
}
```

Contoh `escalated` (keluhan):

```json
{
  "status": "escalated",
  "answer": "Mohon maaf atas ketidaknyamanannya, Kak. Keluhan Kakak sudah kami catat dan diteruskan ke pemilik untuk ditindaklanjuti. Agar lebih cepat dibantu, mohon sertakan kode pesanan Kakak.",
  "route": "escalate_complaint",
  "intent": {
    "label": "keluhan",
    "confidence": 0.8853,
    "final_label": "keluhan",
    "threshold": 0.5,
    "low_confidence": false
  },
  "forward_to_owner": true,
  "fallback_reason": null,
  "sources": [],
  "session_id": "sess-123",
  "request_id": "b4d01d71b13a42e2ad20ec83bff446de",
  "latency_ms": 1,
  "warnings": []
}
```

Contoh `fallback` (LLM timeout; HTTP tetap 200):

```json
{
  "status": "fallback",
  "answer": "Terima kasih atas pertanyaannya, Kak. Pertanyaan ini akan dijawab langsung oleh admin kami ya.",
  "route": "fallback_admin",
  "intent": {
    "label": "tanya_produk",
    "confidence": 0.9465,
    "final_label": "tanya_produk",
    "threshold": 0.5,
    "low_confidence": false
  },
  "forward_to_owner": true,
  "fallback_reason": "LLM_TIMEOUT",
  "sources": [
    {
      "id": "menu-2",
      "type": "menu",
      "title": "Kulit",
      "score": 0.7561
    },
    {
      "id": "menu-daftar",
      "type": "menu",
      "title": "Daftar menu",
      "score": 0.2036
    }
  ],
  "session_id": "sess-123",
  "request_id": "52040a252710489c95bb7eb5fe90182a",
  "latency_ms": 4,
  "warnings": []
}
```

Nilai `fallback_reason`:

| Kode | Penyebab |
|---|---|
| `LLM_TIMEOUT`, `LLM_UNAVAILABLE`, `LLM_QUOTA_EXCEEDED`, `LLM_AUTH_ERROR`, `LLM_MODEL_NOT_FOUND`, `LLM_BAD_RESPONSE` | LLM bermasalah atau kuota habis |
| `LLM_NOT_CONFIGURED` | API key LLM belum diatur |
| `EMBEDDING_TIMEOUT`, `EMBEDDING_QUOTA_EXCEEDED`, `EMBEDDING_NOT_CONFIGURED`, `EMBEDDING_UNAVAILABLE` | Embedding bermasalah |
| `NOT_IN_KNOWLEDGE_BASE` | Informasi yang ditanyakan tidak ada di menu/prosedur |
| `LOW_CONFIDENCE` | Klasifikator ragu pada pertanyaan keluhan |
| `NO_RELEVANT_CONTEXT` (pada `refused`) | Pertanyaan tidak mirip dengan basis pengetahuan (retrieval guard) |
| `OUT_OF_CONTEXT_INTENT`, `OUT_OF_CONTEXT_REQUEST`, `LLM_REFUSED` (pada `refused`) | Di luar konteks usaha atau terdeteksi sebagai prompt injection |
| `COMPLAINT_KEYWORD` (pada `escalated`) | Pola keluhan terdeteksi |

### POST /api/v1/classify

Request `{"text": "..."}` (aturan sama dengan `question`). Respons: `intent` dan `probabilities` untuk 4 kelas.

```json
{
  "intent": {
    "label": "pemesanan",
    "confidence": 0.683,
    "final_label": "pemesanan",
    "threshold": 0.5,
    "low_confidence": false
  },
  "probabilities": {
    "keluhan": 0.1145,
    "lainnya": 0.1274,
    "pemesanan": 0.683,
    "tanya_produk": 0.0752
  },
  "request_id": "4f17dc6f63ed48d197522c9d522644a4"
}
```

### POST /api/v1/knowledge/sync

Opsional: backend boleh memanggil ini saat pemilik mengubah menu, atau cukup mengirim `menu` pada setiap `/api/v1/chat`. Indeks hanya dibangun ulang bila isi berubah. `faqs` hanya untuk FAQ yang sudah disetujui pemilik.

```json
{
  "documents": 14,
  "menu_items": 2,
  "faqs": 1,
  "embedding_provider": "local-tfidf",
  "request_id": "fbe00c3bfeed4bbcb48867e9ea08c899"
}
```

### GET /api/v1/history

Query: `session_id`, `route`, `forward_to_owner` (bool), `limit` (1-200, bawaan 50), `offset`. Urutan terbaru dulu.
Antrean admin: `GET /api/v1/history?forward_to_owner=true`. Pertanyaan yang tersimpan sudah disamarkan (nomor telepon dan email diganti `[NOMOR]` dan `[EMAIL]`).

```json
{
  "count": 1,
  "items": [
    {
      "id": 3,
      "session_id": "sess-123",
      "question": "Pesanan saya sudah 1 jam belum sampai",
      "intent": "keluhan",
      "route": "escalate_complaint",
      "status": "escalated",
      "forward_to_owner": true,
      "fallback_reason": null
    }
  ]
}
```

## Error

Format seragam:

```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Data yang dikirim tidak valid.",
    "details": [
      {
        "field": "question",
        "message": "Pertanyaan tidak boleh kosong."
      },
      {
        "field": "menu.0.price",
        "message": "Input should be greater than or equal to 0"
      }
    ]
  },
  "request_id": "bf4084e77d104ff49133da241cae247a"
}
```

| HTTP | `error.code` | Penyebab |
|---|---|---|
| 401 | `UNAUTHORIZED` | `X-API-Key` salah atau tidak dikirim |
| 404 / 405 | `NOT_FOUND` / `METHOD_NOT_ALLOWED` | Path atau metode salah |
| 422 | `INVALID_INPUT` | Input tidak valid; `details` berisi `field` dan `message` |
| 429 | `RATE_LIMITED` | Batas laju per sesi terlampaui (header `Retry-After`) |
| 500 | `INTERNAL_ERROR` | Kesalahan tak terduga (tanpa rincian internal) |
| 503 | `MODEL_NOT_READY` | Model gagal dimuat saat start |

Contoh 401: `{"error": {"code": "UNAUTHORIZED", "message": "API key tidak valid atau tidak dikirim (header X-API-Key)."}, "request_id": "386a573fead1482eafbed3620dd8266f"}`
Contoh 429: `{"error": {"code": "RATE_LIMITED", "message": "Terlalu banyak permintaan. Coba lagi dalam 60 detik."}, "request_id": "7acad976d9d14f52af7b8a44b66f7bd8"}`

## Contoh pemanggilan dari backend Express (Axios)

```javascript
const axios = require('axios');

const ai = axios.create({
  baseURL: process.env.AI_SERVICE_URL,
  timeout: 25000,                                   // cold start layanan gratis bisa lama
  headers: { 'X-API-Key': process.env.AI_SERVICE_API_KEY },   // jangan pernah dikirim ke frontend
});

const FALLBACK = {
  answer: 'Maaf Kak, asisten sedang tidak tersedia. Pertanyaan Kakak akan dijawab admin.',
  status: 'fallback', forward_to_owner: true,
};

router.post('/api/v1/assistant/chat', async (req, res) => {
  const { question, sessionId } = req.body;
  const menu = (await db.menu.findAll()).map(m => ({ id: m.id, name: m.name, price: m.price, is_available: m.isAvailable }));
  try {
    const { data } = await ai.post('/api/v1/chat', { question, session_id: sessionId, menu });
    if (data.forward_to_owner) await db.adminQueue.create({ question, sessionId, status: data.status, reason: data.fallback_reason });
    return res.json({ answer: data.answer, status: data.status });
  } catch (err) {
    if (err.response?.status === 422) return res.status(400).json({ message: 'Pertanyaan tidak valid.', details: err.response.data.error.details });
    if (err.response?.status === 429) return res.status(429).json({ message: 'Terlalu banyak permintaan, coba lagi sebentar.' });
    return res.json(FALLBACK);                       // layanan AI mati/timeout: pemesanan tetap berjalan
  }
});
```

## Status Penyelarasan dengan Backend Express (`ai-fullstack`)

| # | Hal | Implementasi Terintegrasi |
|---|---|---|
| 1 | Endpoint backend untuk chat pelanggan | `POST /api/v1/chat` (backend Express) → `POST /api/v1/chat` (FastAPI) via `backend/src/lib/aiClient.js` |
| 2 | Pengiriman menu & sinkronisasi | Backend mengirim `menu` pada setiap `/api/v1/chat` dan memanggil `/api/v1/knowledge/sync` otomatis saat admin mengubah menu |
| 3 | Antrean admin & riwayat | Layanan AI menyimpan `ai_chat_history`; backend menyimpan `percakapan_chat`/`pesan_chat` dan mem-proxy antrean lewat `GET /api/v1/admin/ai/history` |
| 4 | Analisis sentimen tambahan | Backend mem-proxy `POST /api/v1/admin/ai/sentiment` → `POST /api/v1/sentiment` (tampil di halaman `/admin/ai`) |
| 5 | Timeout & fallback | Timeout 25 detik; 429/422 diteruskan dengan pesan jelas; layanan mati/timeout jatuh ke `fallback` tanpa mengganggu pemesanan |
| 6 | Pengelolaan `SERVICE_API_KEY` | Disimpan sebagai environment variable di backend (`AI_SERVICE_API_KEY`) dan layanan AI (`SERVICE_API_KEY`), tidak pernah dikirim ke frontend |
