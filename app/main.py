"""Layanan AI Abata Saudi Fried Chicken (FastAPI).

Jalankan:  uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000

Dipanggil HANYA oleh backend aplikasi (Express), bukan langsung dari frontend:
autentikasi memakai header X-API-Key dan CORS dimatikan secara bawaan.
"""
import logging
import re
import secrets
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .classifier import IntentClassifier
from .config import SERVICE_VERSION, Settings
from .errors import ModelNotReady, ServiceError, Unauthorized, error_payload
from .history import History
from .knowledge import KnowledgeBase, build_embedder
from .llm import build_llm
from .schemas import (ChatRequest, ChatResponse, ClassifyRequest, ClassifyResponse, ErrorResponse, HistoryItem, HistoryResponse,
                      SentimentRequest, SentimentResponse, SyncRequest, SyncResponse)
from .sentiment import SentimentAnalyzer
from .service import ChatService

log = logging.getLogger("ai-service")
_RID = re.compile(r"^[A-Za-z0-9\-_.]{8,64}$")

DESCRIPTION = """
Layanan AI untuk asisten virtual **Abata Saudi Fried Chicken**: klasifikasi intent pertanyaan pelanggan,
RAG (embedding + FAISS) atas menu dan prosedur pemesanan, jawaban oleh LLM, dan riwayat di database.

**Alur `/api/v1/chat`:** klasifikasi intent → `tanya_produk`/`pemesanan` dijawab lewat RAG + LLM,
`keluhan` diteruskan ke pemilik, `lainnya` ditolak dengan sopan. Jika LLM/embedding gagal atau kuota habis,
status `fallback` dikembalikan (HTTP 200) dan alur pemesanan tidak terpengaruh.

**Autentikasi:** kirim header `X-API-Key` (hanya dari backend; jangan pernah dari browser).
**Kontrak lengkap:** lihat `docs/API_CONTRACT.md`.
"""
TAGS = [{"name": "chat", "description": "Asisten AI untuk pelanggan"},
        {"name": "model", "description": "Klasifikasi intent dan informasi model"},
        {"name": "knowledge", "description": "Sinkronisasi menu/FAQ ke basis pengetahuan RAG"},
        {"name": "admin", "description": "Riwayat dan antrean untuk admin"},
        {"name": "ops", "description": "Kesehatan layanan"}]
ERR = {422: {"model": ErrorResponse}, 401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


def create_app(settings: Optional[Settings] = None, llm=None, embedder=None, history: Optional[History] = None) -> FastAPI:
    """Pabrik aplikasi. Parameter llm/embedder/history untuk injeksi saat pengujian."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = settings or Settings.from_env()
    app = FastAPI(title="Abata AI Service", version=SERVICE_VERSION, description=DESCRIPTION, openapi_tags=TAGS,
                  docs_url="/docs" if s.enable_docs else None, redoc_url="/redoc" if s.enable_docs else None,
                  openapi_url="/openapi.json" if s.enable_docs else None)
    app.state.settings = s
    app.state.service = None
    app.state.sentiment = None
    app.state.startup_error = None

    try:
        classifier = IntentClassifier(s.model_path, s.model_info_path, s.confidence_threshold)
        if Path(s.sentiment_model_path).exists():
            try:
                app.state.sentiment = SentimentAnalyzer(s.sentiment_model_path, s.sentiment_info_path)
            except Exception as e:
                log.warning("Model sentimen tambahan belum dimuat: %s", e)
        kb = KnowledgeBase(embedder or build_embedder(s), s.index_dir)
        try:
            kb.ensure(None)                                 # bangun indeks awal (katalog bawaan + prosedur)
        except Exception as e:                              # embedding belum siap: layanan tetap hidup, chat -> fallback
            log.warning("Indeks awal belum dibangun: %s", e)
        app.state.classifier, app.state.kb = classifier, kb
        app.state.service = ChatService(s, classifier, kb, llm if llm is not None else build_llm(s), history or History(s.database_url))
        if not s.service_api_key:
            log.warning("SERVICE_API_KEY kosong: autentikasi NONAKTIF. Jangan dipakai di produksi.")
        if kb.menu_confirmation_pending:
            log.warning("Memakai katalog menu bawaan; harga dan ketersediaan masih perlu konfirmasi pemilik.")
    except Exception as e:                                  # mis. file model tidak ada
        log.exception("Gagal memuat layanan")
        app.state.startup_error = str(e)

    if s.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(s.allowed_origins), allow_methods=["GET", "POST"], allow_headers=["*"])

    # ------------------------------------------------------------ middleware, error handler
    @app.middleware("http")
    async def request_id_mw(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        request.state.request_id = rid if _RID.match(rid) else uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    def rid_of(request: Request) -> str:
        return getattr(request.state, "request_id", "-")

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError):
        return JSONResponse(error_payload(exc.code, exc.message, rid_of(request), exc.details), status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": str(e["msg"]).replace("Value error, ", "")} for e in exc.errors()]
        return JSONResponse(error_payload("INVALID_INPUT", "Data yang dikirim tidak valid.", rid_of(request), details), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_handler(request: Request, exc: StarletteHTTPException):
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return JSONResponse(error_payload(code, str(exc.detail), rid_of(request)), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        log.exception("Error tak terduga [%s]", rid_of(request))
        return JSONResponse(error_payload("INTERNAL_ERROR", "Terjadi kesalahan pada layanan AI.", rid_of(request)), status_code=500)

    # ------------------------------------------------------------ dependency
    api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False,
                                  description="SERVICE_API_KEY yang dipakai backend. Di Swagger: klik tombol Authorize lalu tempel nilainya. Jika autentikasi dimatikan (SERVICE_API_KEY kosong), boleh dikosongkan.")

    def require_key(key: Optional[str] = Depends(api_key_scheme)):
        if s.service_api_key:
            if not key or not secrets.compare_digest(key.encode(), s.service_api_key.encode()):
                raise Unauthorized()

    def get_service(request: Request) -> ChatService:
        if request.app.state.service is None:
            raise ModelNotReady(f"Layanan belum siap: {request.app.state.startup_error or 'inisialisasi gagal'}")
        return request.app.state.service

    def client_key(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    # ------------------------------------------------------------ endpoint
    @app.get("/health", tags=["ops"], summary="Cek kesehatan layanan (tanpa autentikasi)")
    def health(request: Request):
        svc: Optional[ChatService] = request.app.state.service
        if svc is None:
            return JSONResponse({"status": "degraded", "error": request.app.state.startup_error, "version": SERVICE_VERSION}, status_code=503)
        return {"status": "ok", "version": SERVICE_VERSION, "model_loaded": True,
                "sentiment_model_loaded": request.app.state.sentiment is not None,
                "preprocessing_matches_training": svc.classifier.preprocessing_matches_training,
                "knowledge_base": svc.kb.summary(),
                "llm": {"configured": svc.llm is not None, "provider": getattr(svc.llm, "name", None), "model": getattr(svc.llm, "model", None)},
                "history_db": svc.history.ping(), "auth_enabled": bool(s.service_api_key)}

    @app.post("/api/v1/classify", response_model=ClassifyResponse, tags=["model"], responses=ERR,
              summary="Klasifikasi intent satu pertanyaan (tanpa LLM)", dependencies=[Depends(require_key)])
    def classify(body: ClassifyRequest, request: Request, svc: ChatService = Depends(get_service)):
        r = svc.classifier.predict(body.text)
        return {"intent": svc._intent_dict(r), "probabilities": r.probabilities, "request_id": rid_of(request)}

    @app.post("/api/v1/sentiment", response_model=SentimentResponse, tags=["model"], responses=ERR,
              summary="Klasifikasi sentimen ulasan/umpan balik pelanggan (positif/negatif, model tambahan)", dependencies=[Depends(require_key)])
    def sentiment(body: SentimentRequest, request: Request):
        analyzer: Optional[SentimentAnalyzer] = request.app.state.sentiment
        if analyzer is None:
            raise ModelNotReady("Model sentimen belum tersedia. Jalankan scripts/train_sentiment.py.")
        r = analyzer.predict(body.text)
        return {"sentiment": {"label": r.label, "confidence": r.confidence}, "probabilities": r.probabilities,
                "data_origin": "synthetic", "request_id": rid_of(request)}

    @app.get("/api/v1/sentiment-info", tags=["model"], responses=ERR, dependencies=[Depends(require_key)],
             summary="Ringkasan model sentimen tambahan dan hasil evaluasinya")
    def sentiment_info(request: Request):
        analyzer: Optional[SentimentAnalyzer] = request.app.state.sentiment
        if analyzer is None:
            raise ModelNotReady("Model sentimen belum tersedia.")
        return analyzer.summary()

    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["chat"], responses=ERR, dependencies=[Depends(require_key)],
              summary="Jawab pertanyaan pelanggan (intent routing + RAG + LLM)")
    def chat(body: ChatRequest, request: Request, svc: ChatService = Depends(get_service)):
        menu = [m.model_dump() for m in body.menu] if body.menu is not None else None
        return svc.handle(body.question, body.session_id, menu, rid_of(request), client_key(request))

    @app.post("/api/v1/knowledge/sync", response_model=SyncResponse, tags=["knowledge"], responses=ERR, dependencies=[Depends(require_key)],
              summary="Sinkronkan menu (dan FAQ yang sudah disetujui pemilik) ke basis pengetahuan")
    def sync(body: SyncRequest, request: Request, svc: ChatService = Depends(get_service)):
        try:
            svc.kb.ensure([m.model_dump() for m in body.menu], [f.model_dump() for f in body.faqs] if body.faqs is not None else None)
        except Exception as e:
            raise ServiceError(503, getattr(e, "code", "EMBEDDING_UNAVAILABLE"), "Basis pengetahuan gagal diperbarui. Coba lagi nanti.") from e
        return {"documents": len(svc.kb.docs), "menu_items": len(body.menu), "faqs": len(body.faqs or []),
                "embedding_provider": svc.kb.embedder.name, "request_id": rid_of(request)}

    @app.get("/api/v1/history", response_model=HistoryResponse, tags=["admin"], responses=ERR, dependencies=[Depends(require_key)],
             summary="Riwayat hasil layanan AI (filter: session, route, forward_to_owner)")
    def history_list(request: Request, session_id: Optional[str] = Query(None, max_length=64), route: Optional[str] = Query(None, max_length=32),
                     forward_to_owner: Optional[bool] = Query(None, description="true = antrean keluhan/pertanyaan untuk admin"),
                     limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), svc: ChatService = Depends(get_service)):
        rows = svc.history.query(session_id, route, forward_to_owner, limit, offset)
        items = [HistoryItem(id=r.id, request_id=r.request_id, session_id=r.session_id, created_at=r.created_at.isoformat(), question=r.question,
                             intent=r.intent, intent_confidence=r.intent_confidence, route=r.route, status=r.status, answer=r.answer,
                             forward_to_owner=r.forward_to_owner, fallback_reason=r.fallback_reason, llm_model=r.llm_model, latency_ms=r.latency_ms) for r in rows]
        return {"items": items, "count": len(items), "request_id": rid_of(request)}

    @app.get("/api/v1/model-info", tags=["model"], responses=ERR, dependencies=[Depends(require_key)], summary="Ringkasan model dan hasil evaluasinya")
    def model_info(svc: ChatService = Depends(get_service)):
        return svc.classifier.summary()

    return app
