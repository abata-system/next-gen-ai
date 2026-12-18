"""Riwayat hasil layanan AI di database (SQLAlchemy). SQLite untuk pengembangan; PostgreSQL (mis. Neon/Railway)
untuk produksi lewat DATABASE_URL agar data persisten."""
import datetime as dt
import logging
from typing import List, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, create_engine, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

log = logging.getLogger("ai-service.history")


def normalize_db_url(url: str) -> str:
    """Neon/Railway memberi 'postgres://' atau 'postgresql://'; SQLAlchemy butuh driver eksplisit."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


class Base(DeclarativeBase):
    pass


class ChatRecord(Base):
    __tablename__ = "ai_chat_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)
    question: Mapped[str] = mapped_column(Text)               # sudah disamarkan (nomor telepon/email)
    intent: Mapped[str] = mapped_column(String(32))
    intent_confidence: Mapped[float] = mapped_column(Float)
    route: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(16))
    answer: Mapped[str] = mapped_column(Text)
    forward_to_owner: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    fallback_reason: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    sources: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    llm_model: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)


class History:
    def __init__(self, url: str):
        url = normalize_db_url(url)
        kwargs = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in url or url in ("sqlite://", "sqlite:///"):
                kwargs["poolclass"] = StaticPool
        else:
            kwargs["pool_pre_ping"] = True
        self.engine = create_engine(url, **kwargs)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as c:
                c.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def save(self, **fields) -> bool:
        """Simpan satu catatan. Kegagalan database TIDAK boleh menggagalkan jawaban ke pelanggan."""
        try:
            with self.Session() as s:
                s.add(ChatRecord(created_at=dt.datetime.now(dt.timezone.utc), **fields))
                s.commit()
            return True
        except Exception:
            log.exception("Gagal menyimpan riwayat chat")
            return False

    def query(self, session_id: Optional[str] = None, route: Optional[str] = None, forward_to_owner: Optional[bool] = None,
              limit: int = 50, offset: int = 0) -> List[ChatRecord]:
        stmt = select(ChatRecord).order_by(ChatRecord.id.desc()).limit(limit).offset(offset)
        if session_id:
            stmt = stmt.where(ChatRecord.session_id == session_id)
        if route:
            stmt = stmt.where(ChatRecord.route == route)
        if forward_to_owner is not None:
            stmt = stmt.where(ChatRecord.forward_to_owner == forward_to_owner)
        with self.Session() as s:
            return list(s.scalars(stmt))
