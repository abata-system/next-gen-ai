"""Konfigurasi layanan AI. Semua nilai dibaca dari environment variable (lihat .env.example)."""
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
SERVICE_VERSION = "1.0.0"
MAX_QUESTION_CHARS = 500
MAX_MENU_ITEMS = 100


def load_dotenv(path: Path = BASE_DIR / ".env") -> None:
    """Baca file .env sederhana (baris KEY=VALUE) agar konfigurasi sama di Windows/Mac/Linux.
    Variabel yang sudah ada di environment TIDAK ditimpa (environment selalu menang)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if " #" in value:                                  # komentar di akhir baris
            value = value.split(" #", 1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = _env(name)
    return default if v == "" else v.lower() in ("1", "true", "yes", "ya", "on")


def _trained_threshold(info_path: Path, fallback: float = 0.5) -> float:
    """Ambang keyakinan hasil notebook (hasil_evaluasi_model.json), bila ada."""
    try:
        return float(json.loads(info_path.read_text(encoding="utf-8")).get("ambang_keyakinan", fallback))
    except Exception:
        return fallback


@dataclass(frozen=True)
class Settings:
    # keamanan
    service_api_key: str = ""                 # kosong = autentikasi dimatikan (HANYA untuk pengembangan lokal)
    allowed_origins: Tuple[str, ...] = ()     # kosong = tanpa CORS (layanan hanya dipanggil backend)
    enable_docs: bool = True                  # Swagger UI di /docs

    # model klasifikasi
    model_path: Path = BASE_DIR / "models" / "model_klasifikasi_pertanyaan.joblib"
    model_info_path: Path = BASE_DIR / "models" / "hasil_evaluasi_model.json"
    sentiment_model_path: Path = BASE_DIR / "models" / "model_sentimen.joblib"
    sentiment_info_path: Path = BASE_DIR / "models" / "hasil_evaluasi_sentimen.json"
    confidence_threshold: float = 0.5

    # LLM (generatif)
    llm_provider: str = "none"                # gemini | openai_compat | mock | none
    gemini_api_key: str = ""
    llm_model: str = "gemini-4-hydrogen"       # nama model Gemini sering berubah: samakan dengan contoh di Google AI Studio (LLM_MODEL)
    llm_api_style: str = "interactions"        # interactions (bawaan, seperti contoh AI Studio) | generate_content
    llm_thinking_level: str = "low"            # minimal | low | medium | high ("" = tidak dikirim); hanya untuk Interactions API
    llm_timeout_s: float = 10.0
    llm_max_retries: int = 1
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 1024          # termasuk token berpikir pada model yang berpikir
    openai_base_url: str = "http://localhost:11434/v1"   # contoh: Ollama (SLM lokal) atau layanan OpenAI-compatible
    openai_api_key: str = ""

    # embedding + vector database (FAISS)
    embedding_provider: str = "local"         # gemini | local
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    embedding_task_types: bool = True         # set false untuk model embedding yang tidak memakai taskType
    retrieval_top_k: int = 3
    retrieval_min_score: float = 0.0          # 0 = retrieval guard nonaktif (kalibrasi dulu: scripts/calibrate_retrieval.py)
    index_dir: Path = BASE_DIR / "data" / "index"

    # database riwayat chat
    database_url: str = f"sqlite:///{BASE_DIR / 'data' / 'chat_history.db'}"

    # batas pemakaian
    rate_limit_per_minute: int = 20

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        base = cls()
        gemini_key = _env("GEMINI_API_KEY")
        provider = _env("LLM_PROVIDER") or ("gemini" if gemini_key else "none")
        emb_provider = _env("EMBEDDING_PROVIDER") or ("gemini" if gemini_key else "local")
        info_path = Path(_env("MODEL_INFO_PATH", str(base.model_info_path)))
        origins = tuple(o.strip() for o in _env("ALLOWED_ORIGINS").split(",") if o.strip())
        is_vercel = bool(_env("VERCEL"))
        default_index_dir = Path("/tmp/abata-index") if is_vercel else base.index_dir
        default_db_url = "sqlite:////tmp/chat_history.db" if is_vercel else base.database_url
        return replace(
            base,
            service_api_key=_env("SERVICE_API_KEY"),
            allowed_origins=origins,
            enable_docs=_env_bool("ENABLE_DOCS", True),
            model_path=Path(_env("MODEL_PATH", str(base.model_path))),
            model_info_path=info_path,
            confidence_threshold=_env_float("CONFIDENCE_THRESHOLD", _trained_threshold(info_path)),
            llm_provider=provider.lower(),
            gemini_api_key=gemini_key,
            llm_model=_env("LLM_MODEL", base.llm_model),
            llm_api_style=_env("LLM_API_STYLE", base.llm_api_style).lower(),
            llm_thinking_level=os.getenv("LLM_THINKING_LEVEL", base.llm_thinking_level).strip().lower(),
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", base.llm_timeout_s),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", base.llm_max_retries),
            llm_temperature=_env_float("LLM_TEMPERATURE", base.llm_temperature),
            llm_max_output_tokens=_env_int("LLM_MAX_OUTPUT_TOKENS", base.llm_max_output_tokens),
            openai_base_url=_env("OPENAI_BASE_URL", base.openai_base_url),
            openai_api_key=_env("OPENAI_API_KEY"),
            embedding_provider=emb_provider.lower(),
            embedding_model=_env("EMBEDDING_MODEL", base.embedding_model),
            embedding_dim=_env_int("EMBEDDING_DIM", base.embedding_dim),
            embedding_task_types=_env_bool("EMBEDDING_TASK_TYPES", True),
            retrieval_top_k=_env_int("RETRIEVAL_TOP_K", base.retrieval_top_k),
            retrieval_min_score=_env_float("RETRIEVAL_MIN_SCORE", 0.30 if emb_provider == "local" else 0.0),   # 0.30 dikalibrasi untuk embedder lokal; Gemini: kalibrasi dulu
            index_dir=Path(_env("INDEX_DIR", str(default_index_dir))),
            database_url=_env("DATABASE_URL", default_db_url),
            rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", base.rate_limit_per_minute),
        )
