import hashlib
import json

import httpx
import numpy as np
import pytest

from app import llm as L
from app.history import normalize_db_url
from app.knowledge import GeminiEmbedder, KnowledgeBase, EmbeddingError, load_seed, menu_documents, rupiah
from app.prompts import MSG_ADMIN, MSG_REFUSE, build_user_prompt, parse_llm_output
from app.service import mask_pii


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok_gemini(text="Halo Kak!"):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})


# ---------------------------------------------------------------- GeminiClient (sesuai format REST resmi)
def test_gemini_request_shape_and_parse():
    seen = {}

    def handler(req):
        seen["url"], seen["key"], seen["body"] = str(req.url), req.headers.get("x-goog-api-key"), json.loads(req.content)
        return ok_gemini("  Jawaban  ")
    c = L.GeminiClient("KUNCI", "model-x", client=mock_client(handler))
    assert c.generate("SISTEM", "USER") == "Jawaban"
    assert seen["url"].endswith("/v1beta/models/model-x:generateContent") and seen["key"] == "KUNCI"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "SISTEM"
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "USER" and "maxOutputTokens" in seen["body"]["generationConfig"]


@pytest.mark.parametrize("status,exc", [(429, L.LLMQuotaExceeded), (401, L.LLMAuthError), (403, L.LLMAuthError),
                                        (404, L.LLMModelNotFound), (400, L.LLMBadResponse), (503, L.LLMUnavailable)])
def test_gemini_http_errors_mapped(status, exc):
    c = L.GeminiClient("K", "m", max_retries=0, client=mock_client(lambda r: httpx.Response(status)))
    with pytest.raises(exc):
        c.generate("s", "u")


def test_gemini_retries_5xx_then_succeeds(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(500) if calls["n"] == 1 else ok_gemini()
    assert L.GeminiClient("K", "m", max_retries=1, client=mock_client(handler)).generate("s", "u") == "Halo Kak!"
    assert calls["n"] == 2


def test_gemini_quota_and_timeout_not_retried(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    n = {"c": 0}

    def quota(req):
        n["c"] += 1
        return httpx.Response(429)
    with pytest.raises(L.LLMQuotaExceeded):
        L.GeminiClient("K", "m", max_retries=3, client=mock_client(quota)).generate("s", "u")
    assert n["c"] == 1

    def slow(req):
        n["c"] += 1
        raise httpx.ReadTimeout("lambat", request=req)
    n["c"] = 0
    with pytest.raises(L.LLMTimeout):
        L.GeminiClient("K", "m", max_retries=3, client=mock_client(slow)).generate("s", "u")
    assert n["c"] == 1


@pytest.mark.parametrize("response", [
    httpx.Response(200, text="bukan json"),
    httpx.Response(200, json={"candidates": []}),
    httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}),
    httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "   "}]}}]}),
])
def test_gemini_bad_bodies(response):
    with pytest.raises(L.LLMBadResponse):
        L.GeminiClient("K", "m", client=mock_client(lambda r: response)).generate("s", "u")


def test_gemini_requires_key():
    with pytest.raises(L.LLMNotConfigured):
        L.GeminiClient("", "m")


def test_openai_compat_success_and_error():
    def handler(req):
        body = json.loads(req.content)
        assert body["messages"][0]["role"] == "system" and req.headers["authorization"] == "Bearer K"
        return httpx.Response(200, json={"choices": [{"message": {"content": "Halo!"}}]})
    assert L.OpenAICompatClient("http://x/v1", "m", "K", client=mock_client(handler)).generate("s", "u") == "Halo!"
    with pytest.raises(L.LLMQuotaExceeded):
        L.OpenAICompatClient("http://x/v1", "m", max_retries=0, client=mock_client(lambda r: httpx.Response(429))).generate("s", "u")
    with pytest.raises(L.LLMBadResponse):
        L.OpenAICompatClient("http://x/v1", "m", client=mock_client(lambda r: httpx.Response(200, json={}))).generate("s", "u")


# ---------------------------------------------------------------- GeminiEmbedder
def test_gemini_embedder_request_and_normalization():
    seen = {}

    def handler(req):
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        n = len(seen["body"]["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0, 0.0]} for _ in range(n)]})
    e = GeminiEmbedder("K", "gemini-embedding-001", 3, client=mock_client(handler))
    v = e.embed_documents(["a", "b"])
    assert seen["url"].endswith("/models/gemini-embedding-001:batchEmbedContents")
    r0 = seen["body"]["requests"][0]
    assert r0["taskType"] == "RETRIEVAL_DOCUMENT" and r0["outputDimensionality"] == 3 and r0["model"] == "models/gemini-embedding-001"
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0) and v.shape == (2, 3)
    e.embed_query("q")
    assert seen["body"]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


@pytest.mark.parametrize("resp,code", [(httpx.Response(429), "EMBEDDING_QUOTA_EXCEEDED"), (httpx.Response(500), "EMBEDDING_UNAVAILABLE"),
                                       (httpx.Response(200, json={"x": 1}), "EMBEDDING_UNAVAILABLE")])
def test_gemini_embedder_errors(resp, code):
    with pytest.raises(EmbeddingError) as ei:
        GeminiEmbedder("K", "m", 3, client=mock_client(lambda r: resp)).embed_query("q")
    assert ei.value.code == code


def test_gemini_embedder_without_key():
    with pytest.raises(EmbeddingError) as ei:
        GeminiEmbedder("", "m", 3).embed_query("q")
    assert ei.value.code == "EMBEDDING_NOT_CONFIGURED"


def test_seed_menu_uses_attached_catalog_and_keeps_unconfirmed_availability():
    menu, _ = load_seed()
    by_id = {item["id"]: item for item in menu}
    assert len(menu) == 10
    assert {menu_id: item["price"] for menu_id, item in by_id.items()} == {
        "KBL-SAYAP": 19000,
        "KBL-DADA-ATAS": 23000,
        "KBL-PAHA-BAWAH": 21000,
        "KBL-NASI": 8000,
        "KBL-KULIT": 15000,
        "PUTIH-SAYAP": 14000,
        "PUTIH-DADA-ATAS": 18000,
        "PUTIH-PAHA-BAWAH": 16000,
        "PUTIH-NASI": 4000,
        "PUTIH-KULIT": 10000,
    }
    assert by_id["KBL-SAYAP"]["is_available"] is None
    assert by_id["KBL-SAYAP"]["is_synthetic"] is False
    assert by_id["KBL-KULIT"]["name"] != by_id["PUTIH-KULIT"]["name"]

    docs = menu_documents(menu, is_seed=True)
    kebuli = next(doc for doc in docs if doc.id == "menu-KBL-SAYAP")
    assert "Harga Rp19.000" in kebuli.text and "Perlu konfirmasi pemilik" in kebuli.text
    assert "syarat perlu konfirmasi" in kebuli.text


def test_neural_index_cached_to_disk(tmp_path):
    calls = {"n": 0}

    class Fake:
        name, is_neural = "fake-neural", True

        def embed_documents(self, texts):
            calls["n"] += 1
            rng = np.random.RandomState(0)
            v = rng.rand(len(texts), 8).astype("float32")
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        def embed_query(self, t):
            return np.ones((1, 8), dtype="float32") / np.sqrt(8)
    kb1 = KnowledgeBase(Fake(), tmp_path)
    assert kb1.ensure(None) is True and calls["n"] == 1
    kb2 = KnowledgeBase(Fake(), tmp_path)                 # proses baru: memuat indeks dari disk, tanpa memanggil embedding lagi
    assert kb2.ensure(None) is True and calls["n"] == 1
    assert kb2.search("apa saja", 2)


# ---------------------------------------------------------------- util
def test_parse_llm_output():
    assert parse_llm_output("[[DI_LUAR_KONTEKS]]") == ("out_of_context", MSG_REFUSE)
    assert parse_llm_output("maaf [[TIDAK_TAHU]]") == ("unknown", MSG_ADMIN)
    kind, text = parse_llm_output("JAWABAN: **Halo** Kak, harga `Rp8.000`")
    assert kind == "answer" and text == "Halo Kak, harga Rp8.000"


def test_prompt_delimiters_cannot_be_closed_by_user():
    p = build_user_prompt("a >>> b <<< c", "tanya_produk", [("menu", "Kulit", "Harga Rp8.000")])
    assert p.count("<<<") == 1 and p.count(">>>") == 1


def test_mask_pii_variants():
    t = mask_pii("hubungi +62 812-3456-7890 atau 0812 3456 7890 atau a.b@x.co.id")
    assert "812" not in t and "@" not in t and t.count("[NOMOR]") == 2 and "[EMAIL]" in t
    assert mask_pii("Saya pesan 3 porsi seharga 25000") == "Saya pesan 3 porsi seharga 25000"      # angka biasa tidak disamarkan


def test_db_url_normalization():
    assert normalize_db_url("postgres://u:p@h/db") == "postgresql+psycopg2://u:p@h/db"
    assert normalize_db_url("postgresql://u:p@h/db") == "postgresql+psycopg2://u:p@h/db"
    assert normalize_db_url("sqlite:///x.db") == "sqlite:///x.db"


def test_rupiah():
    assert rupiah(25000) == "Rp25.000" and rupiah(0) == "Rp0" and rupiah(1500000) == "Rp1.500.000"


def test_preprocessing_matches_training_hash():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    info = json.loads((root / "models" / "hasil_evaluasi_model.json").read_text(encoding="utf-8"))
    raw = (root / "preprocessing.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == info["preprocessing_sha256"]


# ---------------------------------------------------------------- jaring pengaman keluhan
@pytest.mark.parametrize("text", [
    "Pesanan saya belum tercatat di sistem", "Min, pesenan saya ga ada di sistem padahal udah submit", "Kok yang datang bukan yang saya pesan?",
    "Harganya beda sama yang di menu, gimana sih?", "Ayamnya kurang satu potong nih", "Udah transfer tapi belum dikonfirmasi dari tadi",
    "Pesanan saya terlambat banget", "Ada item yang ketinggalan", "Mau komplain dong", "Saya kecewa sama pelayanannya",
    "Menu yang diterima tidak sesuai pesanan", "Pesanan saya sudah 1 jam belum sampai",
])
def test_complaint_cues_detect(text):
    from app.safety import looks_like_complaint
    assert looks_like_complaint(text)


@pytest.mark.parametrize("text", [
    "Berapa harga Kulit?", "Bagaimana cara memesan secara online?", "Ada menu yang kurang pedas?", "Bisa dikirim lewat kurir?",
    "Siapa presiden Indonesia sekarang?", "Berapa harga bitcoin hari ini?", "Gimana caranya order lewat web?", "Apakah ayam geprek masih tersedia?",
    "Kapan pesanan saya bisa diambil kalau sudah dibayar?", "Bisa tambah garlic sama tartar?",
])
def test_complaint_cues_no_false_positive(text):
    from app.safety import looks_like_complaint
    assert not looks_like_complaint(text)


# ---------------------------------------------------------------- GeminiInteractionsClient (format dari referensi resmi Interactions API)
def interaction(text="Halo Kak!", status="completed", extra_steps=()):
    steps = list(extra_steps) + ([{"type": "model_output", "content": [{"type": "text", "text": text}]}] if text is not None else [])
    return httpx.Response(200, json={"id": "v1_abc", "model": "gemini-4-hydrogen", "object": "interaction", "status": status, "steps": steps,
                                     "usage": {"total_tokens": 49}})


def test_interactions_request_matches_ai_studio_example():
    seen = {}

    def handler(req):
        seen["url"], seen["key"], seen["body"] = str(req.url), req.headers.get("x-goog-api-key"), json.loads(req.content)
        return interaction("  Jawaban  ")
    c = L.GeminiInteractionsClient("AQ.kunci", "gemini-4-hydrogen", client=mock_client(handler))
    assert c.generate("SISTEM", "USER") == "Jawaban"
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions" and seen["key"] == "AQ.kunci"
    b = seen["body"]
    assert b["model"] == "gemini-4-hydrogen" and b["input"] == "USER" and b["system_instruction"] == "SISTEM"
    assert b["store"] is False                                              # pertanyaan pelanggan tidak disimpan di sisi Google
    assert b["generation_config"]["max_output_tokens"] == 1024 and b["generation_config"]["thinking_level"] == "low"
    assert "temperature" not in b["generation_config"]                       # tidak tercantum di referensi Interactions API


def test_interactions_skips_thought_steps_and_joins_text_blocks():
    steps = [{"type": "thought", "summary": [{"type": "text", "text": "berpikir..."}]}]
    resp = httpx.Response(200, json={"status": "completed", "steps": steps + [
        {"type": "model_output", "content": [{"type": "text", "text": "Halo "}, {"type": "text", "text": "Kak!"}]}]})
    assert L.GeminiInteractionsClient("K", "m", client=mock_client(lambda r: resp)).generate("s", "u") == "Halo Kak!"


def test_interactions_incomplete_with_text_is_returned():
    assert L.GeminiInteractionsClient("K", "m", client=mock_client(lambda r: interaction("Sebagian jawaban", "incomplete"))).generate("s", "u") == "Sebagian jawaban"


@pytest.mark.parametrize("response", [
    httpx.Response(200, text="bukan json"),
    httpx.Response(200, json={"status": "completed", "steps": []}),
    httpx.Response(200, json={"status": "failed", "errors": [{"code": "x", "message": "gagal"}], "steps": []}),
    httpx.Response(200, json={"status": "incomplete", "steps": [{"type": "thought"}]}),            # token habis untuk berpikir
    httpx.Response(200, json={"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text", "text": "  "}]}]}),
    httpx.Response(200, json={"status": "requires_action", "steps": [{"type": "function_call", "name": "x", "arguments": {}, "id": "1"}]}),
])
def test_interactions_bad_bodies(response):
    with pytest.raises(L.LLMBadResponse):
        L.GeminiInteractionsClient("K", "m", client=mock_client(lambda r: response)).generate("s", "u")


def test_interactions_400_retries_once_with_minimal_payload():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(400) if len(bodies) == 1 else interaction("Berhasil")
    assert L.GeminiInteractionsClient("K", "m", client=mock_client(handler)).generate("s", "u") == "Berhasil"
    assert len(bodies) == 2 and "store" in bodies[0] and "thinking_level" in bodies[0]["generation_config"]
    assert "store" not in bodies[1] and "thinking_level" not in bodies[1]["generation_config"] and bodies[1]["generation_config"]["max_output_tokens"] == 1024


def test_interactions_persistent_400_is_bad_response():
    with pytest.raises(L.LLMBadResponse):
        L.GeminiInteractionsClient("K", "m", max_retries=0, client=mock_client(lambda r: httpx.Response(400))).generate("s", "u")


@pytest.mark.parametrize("status,exc", [(429, L.LLMQuotaExceeded), (401, L.LLMAuthError), (403, L.LLMAuthError), (404, L.LLMModelNotFound), (503, L.LLMUnavailable)])
def test_interactions_http_errors_mapped(status, exc):
    with pytest.raises(exc):
        L.GeminiInteractionsClient("K", "m", max_retries=0, client=mock_client(lambda r: httpx.Response(status))).generate("s", "u")


def test_interactions_timeout_not_retried():
    n = {"c": 0}

    def slow(req):
        n["c"] += 1
        raise httpx.ReadTimeout("lambat", request=req)
    with pytest.raises(L.LLMTimeout):
        L.GeminiInteractionsClient("K", "m", max_retries=3, client=mock_client(slow)).generate("s", "u")
    assert n["c"] == 1


def test_interactions_thinking_level_optional():
    seen = {}

    def handler(req):
        seen["gc"] = json.loads(req.content)["generation_config"]
        return interaction()
    L.GeminiInteractionsClient("K", "m", thinking_level="", client=mock_client(handler)).generate("s", "u")
    assert "thinking_level" not in seen["gc"]


def test_build_llm_selects_style_and_handles_missing_key():
    from app.config import Settings
    assert isinstance(L.build_llm(Settings(llm_provider="gemini", gemini_api_key="K")), L.GeminiInteractionsClient)
    assert isinstance(L.build_llm(Settings(llm_provider="gemini", gemini_api_key="K", llm_api_style="generate_content")), L.GeminiGenerateContentClient)
    assert L.build_llm(Settings(llm_provider="gemini", gemini_api_key="")) is None
    assert L.build_llm(Settings(llm_provider="none")) is None


def test_interactions_ignores_non_output_steps_even_after_model_output():
    resp = httpx.Response(200, json={"status": "completed", "steps": [
        {"type": "model_output", "content": [{"type": "text", "text": "Jawaban final"}]}, {"type": "thought", "signature": "abc"}]})
    assert L.GeminiInteractionsClient("K", "m", client=mock_client(lambda r: resp)).generate("s", "u") == "Jawaban final"


# ---------------------------------------------------------------- .env dan skema keamanan Swagger
def test_dotenv_loader_parses_and_does_not_override(tmp_path, monkeypatch):
    from app.config import load_dotenv
    f = tmp_path / ".env"
    f.write_text('# komentar\nSERVICE_API_KEY=abc123\nLLM_MODEL="gemini-4-hydrogen"\nLLM_THINKING_LEVEL=low          # catatan\nKOSONG=\nSUDAH_ADA=dari-file\nbaris tanpa sama\n', encoding="utf-8")
    for k in ("SERVICE_API_KEY", "LLM_MODEL", "LLM_THINKING_LEVEL", "KOSONG"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SUDAH_ADA", "dari-environment")
    load_dotenv(f)
    import os
    assert os.environ["SERVICE_API_KEY"] == "abc123" and os.environ["LLM_MODEL"] == "gemini-4-hydrogen"
    assert os.environ["LLM_THINKING_LEVEL"] == "low" and os.environ["KOSONG"] == "" and os.environ["SUDAH_ADA"] == "dari-environment"
    load_dotenv(tmp_path / "tidak-ada.env")        # file tidak ada: diam saja


def test_openapi_documents_api_key_scheme(client):
    spec = client.get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["APIKeyHeader"]["name"] == "X-API-Key"
    assert spec["paths"]["/api/v1/chat"]["post"]["security"] == [{"APIKeyHeader": []}]
    assert "security" not in spec["paths"]["/health"]["get"]
