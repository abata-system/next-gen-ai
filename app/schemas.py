"""Skema request/response (menjadi dasar kontrak API dan dokumentasi Swagger)."""
import re
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import MAX_MENU_ITEMS, MAX_QUESTION_CHARS

Intent = Literal["tanya_produk", "pemesanan", "keluhan", "lainnya"]
Status = Literal["answered", "refused", "escalated", "fallback"]
Route = Literal["rag_answer", "refuse_out_of_context", "escalate_complaint", "fallback_admin"]
_SESSION_RE = re.compile(r"^[A-Za-z0-9_\-:.]{1,64}$")


def _clean_question(v: str) -> str:
    v = re.sub(r"\s+", " ", (v or "")).strip()
    if not v:
        raise ValueError("Pertanyaan tidak boleh kosong.")
    if len(v) > MAX_QUESTION_CHARS:
        raise ValueError(f"Pertanyaan maksimal {MAX_QUESTION_CHARS} karakter.")
    return v


class MenuItem(BaseModel):
    id: Union[int, str] = Field(..., description="ID menu dari database backend")
    name: str = Field(..., min_length=1, max_length=100, examples=["Paket Nasi Kebuli Sayap"])
    price: int = Field(..., ge=0, le=10_000_000, description="Harga dalam rupiah (bilangan bulat)", examples=[19000])
    is_available: Optional[bool] = Field(None, description="Status ketersediaan; null berarti belum dikonfirmasi")
    description: Optional[str] = Field(None, max_length=300)
    category: Optional[str] = Field(None, max_length=50)
    availability_status: Optional[str] = Field(None, max_length=100)
    rice_type: Optional[str] = Field(None, max_length=50)
    main_item: Optional[str] = Field(None, max_length=100)
    menu_note: Optional[str] = Field(None, max_length=300)


class FaqItem(BaseModel):
    question: str = Field(..., min_length=3, max_length=200)
    answer: str = Field(..., min_length=3, max_length=600)


class ClassifyRequest(BaseModel):
    text: str = Field(..., examples=["Berapa harga Paket Nasi Kebuli Sayap?"])
    _v = field_validator("text")(lambda cls, v: _clean_question(v))


class IntentInfo(BaseModel):
    label: Intent = Field(..., description="Kelas prediksi model")
    confidence: float = Field(..., ge=0, le=1)
    final_label: Intent = Field(..., description="Kelas setelah ambang keyakinan: confidence < threshold menjadi 'lainnya'")
    threshold: float
    low_confidence: bool


class ClassifyResponse(BaseModel):
    intent: IntentInfo
    probabilities: dict
    request_id: str


SentimentLabel = Literal["positif", "negatif"]


class SentimentRequest(BaseModel):
    text: str = Field(..., examples=["Ayamnya enak banget dan pengirimannya cepat!"])
    _v = field_validator("text")(lambda cls, v: _clean_question(v))


class SentimentInfo(BaseModel):
    label: SentimentLabel = Field(..., description="Prediksi sentimen: positif atau negatif")
    confidence: float = Field(..., ge=0, le=1)


class SentimentResponse(BaseModel):
    sentiment: SentimentInfo
    probabilities: dict
    data_origin: str = "synthetic"
    request_id: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "question": "Berapa harga Paket Nasi Kebuli Sayap?",
        "session_id": "sess-123",
        "menu": [{"id": "KBL-SAYAP", "name": "Paket Nasi Kebuli Sayap", "price": 19000, "is_available": None,
                  "availability_status": "Perlu konfirmasi pemilik"}],
    }]})
    question: str = Field(..., description=f"Pertanyaan pelanggan, 1-{MAX_QUESTION_CHARS} karakter")
    session_id: Optional[str] = Field(None, description="ID sesi chat dari backend (opsional, untuk riwayat dan pembatasan permintaan)")
    menu: Optional[List[MenuItem]] = Field(None, max_length=MAX_MENU_ITEMS,
                                           description="Menu dan harga dari database. Ketersediaan boleh null jika belum dikonfirmasi. Jika tidak dikirim, dipakai data tersinkron terakhir atau katalog bawaan.")
    _q = field_validator("question")(lambda cls, v: _clean_question(v))

    @field_validator("session_id")
    @classmethod
    def _session(cls, v):
        if v is not None and not _SESSION_RE.match(v):
            raise ValueError("session_id hanya boleh berisi huruf, angka, '_', '-', ':' atau '.', maksimal 64 karakter.")
        return v


class SourceRef(BaseModel):
    id: str
    type: str
    title: str
    score: float


class ChatResponse(BaseModel):
    status: Status = Field(..., description="answered: dijawab AI | refused: ditolak sopan (di luar konteks) | escalated: keluhan diteruskan ke pemilik | fallback: AI tidak bisa menjawab, akan dijawab admin")
    answer: str = Field(..., description="Teks yang ditampilkan ke pelanggan (selalu terisi)")
    route: Route
    intent: IntentInfo
    forward_to_owner: bool = Field(..., description="true jika pemilik/admin perlu menindaklanjuti")
    fallback_reason: Optional[str] = Field(None, description="Kode alasan bila status bukan 'answered' (mis. LLM_TIMEOUT, LLM_QUOTA_EXCEEDED, NO_RELEVANT_CONTEXT)")
    sources: List[SourceRef] = []
    session_id: Optional[str] = None
    request_id: str
    latency_ms: int
    warnings: List[str] = []


class SyncRequest(BaseModel):
    menu: List[MenuItem] = Field(..., min_length=1, max_length=MAX_MENU_ITEMS)
    faqs: Optional[List[FaqItem]] = Field(None, max_length=50, description="FAQ tambahan yang sudah disetujui pemilik")


class SyncResponse(BaseModel):
    documents: int
    menu_items: int
    faqs: int
    embedding_provider: str
    request_id: str


class HistoryItem(BaseModel):
    id: int
    request_id: str
    session_id: Optional[str]
    created_at: str
    question: str
    intent: str
    intent_confidence: float
    route: str
    status: str
    answer: str
    forward_to_owner: bool
    fallback_reason: Optional[str]
    llm_model: Optional[str]
    latency_ms: int


class HistoryResponse(BaseModel):
    items: List[HistoryItem]
    count: int
    request_id: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Optional[list] = None


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str
