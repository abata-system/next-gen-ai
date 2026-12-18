"""Basis pengetahuan RAG: dokumen (menu, prosedur, FAQ) -> embedding -> vector database FAISS.

Dua penyedia embedding:
- GeminiEmbedder : model embedding neural lewat API (produksi; memenuhi checklist "model embedding").
- LocalTfidfEmbedder : vektor leksikal char n-gram TF-IDF, tanpa jaringan (pengembangan lokal, CI, dan cadangan).
  BUKAN model embedding neural: dipakai agar layanan dan tes bisa berjalan tanpa API key.
"""
import csv
import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import faiss
import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import BASE_DIR, Settings

log = logging.getLogger("ai-service.knowledge")
SEED_MENU_WARNING = "menu_data_pending_owner_confirmation"


class EmbeddingError(Exception):
    def __init__(self, message: str, code: str = "EMBEDDING_UNAVAILABLE"):
        super().__init__(message)
        self.code = code


@dataclass
class Document:
    id: str
    type: str            # menu | prosedur | faq
    title: str
    text: str
    is_seed: bool = False


def rupiah(n: int) -> str:
    return "Rp" + f"{int(n):,}".replace(",", ".")


def menu_documents(menu: Sequence[dict], is_seed: bool) -> List[Document]:
    docs = []
    for m in menu:
        status = _availability_text(m)
        extra = f" {m['description']}" if m.get("description") else ""
        details = []
        if m.get("category"):
            details.append(f"Kategori: {m['category']}")
        if m.get("rice_type"):
            details.append(f"Jenis nasi: {m['rice_type']}")
        if m.get("main_item"):
            details.append(f"Lauk: {m['main_item']}")
        if m.get("menu_note"):
            details.append(f"Catatan, perlu konfirmasi: {m['menu_note']}")
        if details:
            extra = f" {'; '.join(details)}.{extra}"
        docs.append(Document(
            id=f"menu-{m['id']}", type="menu", title=m["name"], is_seed=is_seed,
            text=f"Menu {m['name']}. Harga {rupiah(m['price'])}. Status: {status}.{extra}"))
    if menu:
        names = "; ".join(
            f"{m['name']} ({rupiah(m['price'])}; ketersediaan: {_availability_text(m)})" for m in menu)
        docs.append(Document(id="menu-daftar", type="menu", title="Daftar menu", is_seed=is_seed,
                             text=f"Daftar menu Abata Saudi Fried Chicken: {names}."))
    return docs


def _availability_text(menu_item: dict) -> str:
    available = menu_item.get("is_available", True)
    if available is None:
        return menu_item.get("availability_status") or "Belum dikonfirmasi pemilik"
    return "Tersedia" if available else "Sedang tidak tersedia"


def faq_documents(faqs: Sequence[dict]) -> List[Document]:
    return [Document(id=f"faq-custom-{i + 1}", type="faq", title=f["question"], text=f"{f['question']} {f['answer']}")
            for i, f in enumerate(faqs)]


def load_seed() -> tuple:
    with (BASE_DIR / "data" / "menu_catalog.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    menu = []
    for row in rows:
        menu.append({
            "id": row["menu_id"],
            "name": row["menu_name"],
            "price": int(row["price"]),
            "is_available": None,
            "availability_status": row["availability_status"],
            "category": row["menu_category"],
            "rice_type": row["rice_type"],
            "main_item": row["main_item"],
            "menu_note": row["menu_note"],
            "data_source": row["data_source"],
            "validation_status": row["validation_status"],
            "is_synthetic": row["is_synthetic"].lower() == "true",
        })
    name_counts = {name: sum(item["name"] == name for item in menu) for name in {item["name"] for item in menu}}
    for item in menu:
        if name_counts[item["name"]] > 1:
            item["name"] = f"{item['name']} (Nasi {item['rice_type']})"
    proc = json.loads((BASE_DIR / "data" / "procedures.json").read_text(encoding="utf-8"))["items"]
    proc_docs = [Document(id=p["id"], type="faq" if p["id"].startswith("faq-") else "prosedur", title=p["title"], text=p["text"]) for p in proc]
    return menu, proc_docs


# ------------------------------------------------------------------ embedder
def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class LocalTfidfEmbedder:
    name = "local-tfidf"
    is_neural = False

    def __init__(self):
        self.vec: Optional[TfidfVectorizer] = None

    @staticmethod
    def _prep(t: str) -> str:
        from preprocessing import preprocess_text      # jalur preprocessing yang sama dengan klasifikator
        return preprocess_text(t)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=self._prep)
        return _normalize(self.vec.fit_transform(texts).toarray())

    def embed_query(self, text: str) -> np.ndarray:
        if self.vec is None:
            raise EmbeddingError("Indeks belum dibangun.")
        return _normalize(self.vec.transform([text]).toarray())


class GeminiEmbedder:
    """Embedding lewat REST Gemini API (batchEmbedContents). Format request mengikuti dokumentasi resmi;
    jalankan scripts/smoke_test_gemini.py dengan API key sungguhan untuk memastikan akun dan nama model valid."""
    is_neural = True

    def __init__(self, api_key: str, model: str, dim: int, timeout: float = 15.0, use_task_types: bool = True,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta", client: Optional[httpx.Client] = None):
        self.api_key, self.model, self.dim, self.use_task_types = api_key, model, dim, use_task_types
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        self.name = f"gemini:{model}:{dim}"

    def _call(self, texts: Sequence[str], task_type: str) -> np.ndarray:
        if not self.api_key:
            raise EmbeddingError("GEMINI_API_KEY belum diatur.", "EMBEDDING_NOT_CONFIGURED")
        out = []
        for i in range(0, len(texts), 100):
            chunk = texts[i:i + 100]
            reqs = []
            for t in chunk:
                r = {"model": f"models/{self.model}", "content": {"parts": [{"text": t}]}, "outputDimensionality": self.dim}
                if self.use_task_types:
                    r["taskType"] = task_type
                reqs.append(r)
            try:
                resp = self.client.post(f"{self.base_url}/models/{self.model}:batchEmbedContents",
                                        headers={"x-goog-api-key": self.api_key, "content-type": "application/json"}, json={"requests": reqs})
            except httpx.TimeoutException as e:
                raise EmbeddingError("Embedding timeout.", "EMBEDDING_TIMEOUT") from e
            except httpx.HTTPError as e:
                raise EmbeddingError(f"Embedding tidak dapat dihubungi: {type(e).__name__}") from e
            if resp.status_code == 429:
                raise EmbeddingError("Kuota embedding habis.", "EMBEDDING_QUOTA_EXCEEDED")
            if resp.status_code != 200:
                raise EmbeddingError(f"Embedding gagal (HTTP {resp.status_code}).")
            try:
                out.extend(e["values"] for e in resp.json()["embeddings"])
            except (KeyError, ValueError, TypeError) as e:
                raise EmbeddingError("Respons embedding tidak sesuai format.") from e
        arr = np.asarray(out, dtype="float32")
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise EmbeddingError("Jumlah vektor embedding tidak sesuai.")
        return _normalize(arr)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._call(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text], "RETRIEVAL_QUERY")


def build_embedder(s: Settings):
    if s.embedding_provider == "gemini":
        return GeminiEmbedder(s.gemini_api_key, s.embedding_model, s.embedding_dim, use_task_types=s.embedding_task_types)
    return LocalTfidfEmbedder()


# ------------------------------------------------------------------ knowledge base
@dataclass
class Hit:
    doc: Document
    score: float


class KnowledgeBase:
    """Menyimpan dokumen dan indeks FAISS (inner product pada vektor ternormalisasi = cosine similarity)."""

    def __init__(self, embedder, index_dir: Path):
        self.embedder, self.index_dir = embedder, Path(index_dir)
        self._lock = threading.Lock()
        self.docs: List[Document] = []
        self.index = None
        self.content_hash = ""
        self.source = "none"           # seed_catalog | backend
        self.built_at = 0.0
        self.extra_docs: List[Document] = []
        self._menu: Optional[list] = None
        self._menu_is_seed = True
        self._seed_menu, self._seed_docs = load_seed()

    # -- hash dokumen + embedder, agar indeks dipakai ulang bila isi tidak berubah
    def _hash(self, docs: Sequence[Document]) -> str:
        payload = json.dumps([[d.id, d.type, d.title, d.text] for d in docs], ensure_ascii=False) + self.embedder.name
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _cache_paths(self, h: str):
        return self.index_dir / f"{h}.faiss", self.index_dir / f"{h}.json"

    def _try_load_cache(self, h: str, docs):
        if not getattr(self.embedder, "is_neural", False):
            return None            # vektor lokal bergantung pada vectorizer, tidak disimpan
        fpath, jpath = self._cache_paths(h)
        if fpath.exists() and jpath.exists():
            try:
                return faiss.read_index(str(fpath))
            except Exception:
                log.warning("Cache indeks rusak, dibangun ulang.")
        return None

    def _save_cache(self, h: str, index):
        if not getattr(self.embedder, "is_neural", False):
            return
        try:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            fpath, jpath = self._cache_paths(h)
            faiss.write_index(index, str(fpath))
            jpath.write_text(json.dumps({"hash": h, "embedder": self.embedder.name}), encoding="utf-8")
        except OSError:
            log.warning("Cache indeks tidak dapat ditulis (disk read-only?).")

    def ensure(self, menu: Optional[Sequence[dict]] = None, faqs: Optional[Sequence[dict]] = None) -> bool:
        """Pastikan indeks sesuai data terbaru; mengembalikan True jika indeks dibangun ulang.
        menu=None memakai menu yang terakhir disinkronkan, atau katalog bawaan bila belum pernah ada."""
        with self._lock:
            if faqs is not None:
                self.extra_docs = faq_documents(faqs)
            if menu is not None:
                self._menu, self._menu_is_seed = list(menu), False
            elif self._menu is None:
                self._menu, self._menu_is_seed = self._seed_menu, True
            docs = menu_documents(self._menu, self._menu_is_seed) + self._seed_docs + self.extra_docs
            h = self._hash(docs)
            if h == self.content_hash and self.index is not None:
                return False
            index = self._try_load_cache(h, docs)
            if index is None:
                vectors = self.embedder.embed_documents([f"{d.title}. {d.text}" for d in docs])
                index = faiss.IndexFlatIP(vectors.shape[1])
                index.add(vectors)
                self._save_cache(h, index)
            self.docs, self.index, self.content_hash, self.built_at = docs, index, h, time.time()
            self.source = "seed_catalog" if self._menu_is_seed else "backend"
            return True

    @property
    def is_dummy(self) -> bool:
        return False

    @property
    def is_seed(self) -> bool:
        return any(d.is_seed for d in self.docs)

    @property
    def menu_confirmation_pending(self) -> bool:
        return any(
            item.get("is_available") is None
            or item.get("availability_status") == "Perlu konfirmasi pemilik"
            or item.get("validation_status") == "Perlu konfirmasi pemilik"
            for item in (self._menu or [])
        )

    def search(self, query: str, k: int = 3, types: Optional[Sequence[str]] = None) -> List[Hit]:
        if self.index is None:
            raise EmbeddingError("Basis pengetahuan belum dibangun.")
        q = self.embedder.embed_query(query)
        scores, ids = self.index.search(q, len(self.docs))
        hits = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            d = self.docs[int(i)]
            if types and d.type not in types:
                continue
            hits.append(Hit(d, float(s)))
            if len(hits) >= k:
                break
        return hits

    def summary(self) -> dict:
        return {"documents": len(self.docs), "source": self.source, "is_dummy": self.is_dummy, "is_seed": self.is_seed,
                "menu_confirmation_pending": self.menu_confirmation_pending, "embedder": self.embedder.name,
                "neural_embedding": bool(getattr(self.embedder, "is_neural", False)), "content_hash": self.content_hash}
