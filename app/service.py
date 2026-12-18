"""Orkestrasi chat: validasi -> klasifikasi intent (router) -> RAG -> LLM -> riwayat.

Pertahanan berlapis terhadap pertanyaan di luar konteks:
  1. klasifikator intent + ambang keyakinan
  2. retrieval guard (pertanyaan tidak mirip dengan basis pengetahuan ditolak sebelum LLM dipanggil)
  3. instruksi dan penanda penolakan pada prompt LLM
Setiap kegagalan LLM/embedding berakhir di fallback 'dijawab admin', alur pemesanan tidak terpengaruh.
"""
import logging
import re
import threading
import time
from collections import defaultdict, deque
from typing import Optional

from .classifier import IntentClassifier, IntentResult
from .config import Settings
from .errors import RateLimited
from .history import History
from .knowledge import SEED_MENU_WARNING, EmbeddingError, KnowledgeBase
from .llm import LLMError
from .safety import is_clear_out_of_context_request, looks_like_complaint
from .prompts import (MSG_ADMIN, MSG_COMPLAINT, MSG_REFUSE, SYSTEM_PROMPT, build_user_prompt, parse_llm_output)

log = logging.getLogger("ai-service.chat")

_PHONE = re.compile(r"(?<!\d)(?:\+?62|0)\s?8[\d\s\-]{7,13}\d")
_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")


def mask_pii(text: str) -> str:
    """Samarkan nomor telepon dan email sebelum diproses LLM atau disimpan."""
    return _EMAIL.sub("[EMAIL]", _PHONE.sub("[NOMOR]", text))


class SlidingWindowLimiter:
    def __init__(self, max_calls: int, window_s: int = 60):
        self.max_calls, self.window_s = max_calls, window_s
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.max_calls <= 0:
            return
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.max_calls:
                raise RateLimited(max(1, int(self.window_s - (now - q[0])) + 1))
            q.append(now)


class ChatService:
    def __init__(self, settings: Settings, classifier: IntentClassifier, kb: KnowledgeBase, llm, history: History):
        self.s, self.classifier, self.kb, self.llm, self.history = settings, classifier, kb, llm, history
        self.limiter = SlidingWindowLimiter(settings.rate_limit_per_minute)

    # ---- util respons
    def _intent_dict(self, r: IntentResult) -> dict:
        return {"label": r.label, "confidence": r.confidence, "final_label": r.final_label,
                "threshold": r.threshold, "low_confidence": r.low_confidence}

    def handle(self, question: str, session_id: Optional[str], menu: Optional[list], request_id: str, client_key: str) -> dict:
        t0 = time.perf_counter()
        self.limiter.check(session_id or client_key)
        q = mask_pii(question)
        warnings = []
        intent = self.classifier.predict(q)

        status, route, answer, forward, reason, sources = self._route(q, intent, menu, warnings)

        latency = int((time.perf_counter() - t0) * 1000)
        saved = self.history.save(
            request_id=request_id, session_id=session_id, question=q, intent=intent.label,
            intent_confidence=intent.confidence, route=route, status=status, answer=answer, forward_to_owner=forward,
            fallback_reason=reason, sources=sources, llm_model=getattr(self.llm, "model", None) if route == "rag_answer" else None,
            latency_ms=latency)
        if not saved:
            warnings.append("history_not_saved")
        return {"status": status, "answer": answer, "route": route, "intent": self._intent_dict(intent), "forward_to_owner": forward,
                "fallback_reason": reason, "sources": sources, "session_id": session_id, "request_id": request_id,
                "latency_ms": latency, "warnings": warnings}

    # ---- keputusan routing
    def _route(self, q: str, intent: IntentResult, menu: Optional[list], warnings: list):
        """Kembalikan (status, route, answer, forward_to_owner, fallback_reason, sources)."""
        label, uncertain = intent.label, intent.low_confidence

        if label == "keluhan" and not uncertain:             # keluhan selalu diteruskan ke pemilik, tidak dijawab AI
            return "escalated", "escalate_complaint", MSG_COMPLAINT, True, None, []
        if looks_like_complaint(q):                          # jaring pengaman pola: keluhan tidak boleh terlewat
            return "escalated", "escalate_complaint", MSG_COMPLAINT, True, "COMPLAINT_KEYWORD", []
        if label == "keluhan":                               # keluhan dengan keyakinan rendah: tetap sampai ke admin
            return "fallback", "fallback_admin", MSG_ADMIN, True, "LOW_CONFIDENCE", []

        if is_clear_out_of_context_request(q) and (uncertain or label == "lainnya"):
            return "refused", "refuse_out_of_context", MSG_REFUSE, False, "OUT_OF_CONTEXT_REQUEST", []

        if label == "lainnya" and not uncertain:
            return "refused", "refuse_out_of_context", MSG_REFUSE, False, "OUT_OF_CONTEXT_INTENT", []

        # tanya_produk / pemesanan (yakin), atau tidak yakin: coba RAG dengan guard
        types = {"tanya_produk": ["menu", "faq"], "pemesanan": ["prosedur", "faq"]}.get(label) if not uncertain else None
        try:
            changed = self.kb.ensure(menu)
            if changed:
                log.info("Basis pengetahuan diperbarui: %s", self.kb.summary())
            hits = self.kb.search(q, self.s.retrieval_top_k, types)
            if not hits and types:                      # jenis dokumen tidak cocok: cari di semua dokumen
                hits = self.kb.search(q, self.s.retrieval_top_k, None)
        except EmbeddingError as e:
            log.warning("Retrieval gagal: %s", e)
            return "fallback", "fallback_admin", MSG_ADMIN, True, e.code, []
        if self.kb.menu_confirmation_pending:
            warnings.append(SEED_MENU_WARNING)

        sources = [{"id": h.doc.id, "type": h.doc.type, "title": h.doc.title, "score": round(h.score, 4)} for h in hits]
        best = hits[0].score if hits else 0.0
        if best < self.s.retrieval_min_score:           # retrieval guard
            return "refused", "refuse_out_of_context", MSG_REFUSE, False, "NO_RELEVANT_CONTEXT", sources

        if self.llm is None:
            return "fallback", "fallback_admin", MSG_ADMIN, True, "LLM_NOT_CONFIGURED", sources
        ctx = [(h.doc.type, h.doc.title, h.doc.text) for h in hits]
        try:
            raw = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(q, intent.final_label if uncertain else label, ctx))
        except LLMError as e:
            log.warning("LLM gagal (%s): %s", e.code, e)
            return "fallback", "fallback_admin", MSG_ADMIN, True, e.code, sources
        kind, text = parse_llm_output(raw)
        if kind == "out_of_context":
            return "refused", "refuse_out_of_context", MSG_REFUSE, False, "LLM_REFUSED", sources
        if kind == "unknown":
            return "fallback", "fallback_admin", MSG_ADMIN, True, "NOT_IN_KNOWLEDGE_BASE", sources
        return "answered", "rag_answer", text, False, None, sources
