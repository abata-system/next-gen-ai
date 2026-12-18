import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.llm import MockLLM  # noqa: E402
from app.main import create_app  # noqa: E402

MENU = [
    {"id": 1, "name": "Paket Nasi Kebuli Sayap", "price": 25000, "is_available": True},
    {"id": 2, "name": "Kulit", "price": 8000, "is_available": True},
    {"id": 3, "name": "Es Teh Manis", "price": 5000, "is_available": False, "description": "Minuman dingin."},
]


@pytest.fixture
def make_client(tmp_path):
    """Pabrik klien uji: LLM tiruan, embedder lokal, SQLite di memori, tanpa jaringan."""
    def _make(llm_mode="answer", api_key="", min_score=0.25, rate=100, llm_none=False):
        s = Settings(service_api_key=api_key, llm_provider="none" if llm_none else "mock", embedding_provider="local",
                     retrieval_min_score=min_score, rate_limit_per_minute=rate, database_url="sqlite://", index_dir=tmp_path / "idx",
                     confidence_threshold=0.5)
        llm = None if llm_none else MockLLM(llm_mode)
        app = create_app(s, llm=llm)
        client = TestClient(app)
        client.llm = llm
        return client
    return _make


@pytest.fixture
def client(make_client):
    return make_client()
