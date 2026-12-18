"""Klien LLM (generatif). Semua kegagalan dipetakan ke LLMError dengan kode yang jelas agar
layanan bisa jatuh ke fallback ('akan dijawab admin') tanpa mengganggu alur pemesanan."""
import logging
import time
from typing import List, Optional

import httpx

from .config import Settings

log = logging.getLogger("ai-service.llm")


class LLMError(Exception):
    code = "LLM_ERROR"
    retryable = False


class LLMNotConfigured(LLMError):
    code = "LLM_NOT_CONFIGURED"


class LLMTimeout(LLMError):
    code = "LLM_TIMEOUT"
    retryable = True


class LLMQuotaExceeded(LLMError):
    code = "LLM_QUOTA_EXCEEDED"


class LLMAuthError(LLMError):
    code = "LLM_AUTH_ERROR"


class LLMModelNotFound(LLMError):
    code = "LLM_MODEL_NOT_FOUND"


class LLMUnavailable(LLMError):
    code = "LLM_UNAVAILABLE"
    retryable = True


class LLMBadResponse(LLMError):
    code = "LLM_BAD_RESPONSE"


def _map_status(status: int, body_hint: str = "") -> LLMError:
    if status == 429:
        return LLMQuotaExceeded("Kuota atau batas laju LLM terlampaui.")
    if status in (401, 403):
        return LLMAuthError("API key LLM ditolak.")
    if status == 404:
        return LLMModelNotFound("Model LLM tidak ditemukan (cek LLM_MODEL).")
    if status >= 500:
        return LLMUnavailable(f"LLM sedang bermasalah (HTTP {status}).")
    return LLMBadResponse(f"Permintaan ke LLM ditolak (HTTP {status}). {body_hint}"[:200])


class _BaseClient:
    name = "base"
    model = ""

    def __init__(self, timeout: float, max_retries: int, client: Optional[httpx.Client] = None):
        self.max_retries = max(0, max_retries)
        self.client = client or httpx.Client(timeout=timeout)

    def _once(self, system: str, user: str) -> str:  # pragma: no cover - diimplementasi subclass
        raise NotImplementedError

    def generate(self, system: str, user: str) -> str:
        attempt = 0
        while True:
            try:
                return self._once(system, user)
            except httpx.TimeoutException as e:
                err: LLMError = LLMTimeout("LLM tidak merespons tepat waktu.")
                err.__cause__ = e
            except httpx.HTTPError as e:
                err = LLMUnavailable(f"LLM tidak dapat dihubungi ({type(e).__name__}).")
                err.__cause__ = e
            except LLMError as e:
                err = e
            # retry hanya untuk 5xx/jaringan; timeout tidak diulang agar pelanggan tidak menunggu lama
            if err.retryable and not isinstance(err, LLMTimeout) and attempt < self.max_retries:
                attempt += 1
                time.sleep(0.4 * attempt)
                continue
            raise err


class GeminiGenerateContentClient(_BaseClient):
    """Gemini lewat endpoint lama `models/{model}:generateContent` (LLM_API_STYLE=generate_content)."""
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout: float = 10.0, max_retries: int = 1, temperature: float = 0.2,
                 max_output_tokens: int = 600, base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 client: Optional[httpx.Client] = None):
        super().__init__(timeout, max_retries, client)
        if not api_key:
            raise LLMNotConfigured("GEMINI_API_KEY belum diatur.")
        self.api_key, self.model = api_key, model
        self.temperature, self.max_output_tokens = temperature, max_output_tokens
        self.base_url = base_url.rstrip("/")

    def _once(self, system: str, user: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_output_tokens},
        }
        resp = self.client.post(f"{self.base_url}/models/{self.model}:generateContent",
                                headers={"x-goog-api-key": self.api_key, "content-type": "application/json"}, json=payload)
        if resp.status_code != 200:
            raise _map_status(resp.status_code)
        try:
            data = resp.json()
        except ValueError as e:
            raise LLMBadResponse("Respons LLM bukan JSON.") from e
        if (data.get("promptFeedback") or {}).get("blockReason"):
            raise LLMBadResponse("Permintaan diblokir oleh filter keamanan LLM.")
        cands = data.get("candidates") or []
        if not cands:
            raise LLMBadResponse("LLM tidak mengembalikan kandidat jawaban.")
        parts = ((cands[0].get("content") or {}).get("parts")) or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise LLMBadResponse("Jawaban LLM kosong.")
        return text


GeminiClient = GeminiGenerateContentClient    # nama lama (kompatibilitas)


class GeminiInteractionsClient(_BaseClient):
    """Gemini lewat Interactions API (bawaan, sama dengan contoh curl di Google AI Studio):
    POST {base}/interactions  dengan body {model, input, system_instruction, generation_config, store}.
    Teks jawaban ada di steps[type=model_output].content[type=text].text (bukan candidates[].content.parts[])."""
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout: float = 10.0, max_retries: int = 1, max_output_tokens: int = 1024,
                 thinking_level: str = "low", base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 client: Optional[httpx.Client] = None):
        super().__init__(timeout, max_retries, client)
        if not api_key:
            raise LLMNotConfigured("GEMINI_API_KEY belum diatur.")
        self.api_key, self.model = api_key, model
        self.max_output_tokens, self.thinking_level = max_output_tokens, thinking_level
        self.base_url = base_url.rstrip("/")

    def _post(self, payload: dict) -> httpx.Response:
        return self.client.post(f"{self.base_url}/interactions",
                                headers={"x-goog-api-key": self.api_key, "content-type": "application/json"}, json=payload)

    def _once(self, system: str, user: str) -> str:
        gen = {"max_output_tokens": self.max_output_tokens}
        minimal = {"model": self.model, "input": user, "system_instruction": system, "generation_config": dict(gen)}
        full = dict(minimal, store=False)                       # store=false: jangan simpan pertanyaan pelanggan di sisi Google
        if self.thinking_level:
            full["generation_config"] = dict(gen, thinking_level=self.thinking_level)
        resp = self._post(full)
        if resp.status_code == 400:                             # model mungkin menolak parameter opsional: ulangi dengan payload minimal
            resp = self._post(minimal)
        if resp.status_code != 200:
            raise _map_status(resp.status_code)
        try:
            data = resp.json()
        except ValueError as e:
            raise LLMBadResponse("Respons LLM bukan JSON.") from e
        if data.get("status") == "failed":
            msg = "; ".join(str(e.get("message", "")) for e in (data.get("errors") or []) if isinstance(e, dict))[:150]
            raise LLMBadResponse(f"Interaksi gagal. {msg}".strip())
        outs = [st for st in (data.get("steps") or []) if isinstance(st, dict) and st.get("type") == "model_output"]
        if not outs:
            raise LLMBadResponse("LLM tidak mengembalikan model_output.")
        text = "".join(b.get("text", "") for b in (outs[-1].get("content") or []) if isinstance(b, dict) and b.get("type") == "text").strip()
        if not text:
            raise LLMBadResponse("Jawaban LLM kosong (mungkin token habis untuk berpikir; naikkan LLM_MAX_OUTPUT_TOKENS).")
        return text


class OpenAICompatClient(_BaseClient):
    """Untuk layanan OpenAI-compatible, termasuk SLM/LLM open-source yang di-host lokal (mis. Ollama, vLLM)."""
    name = "openai_compat"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 10.0, max_retries: int = 1,
                 temperature: float = 0.2, max_output_tokens: int = 600, client: Optional[httpx.Client] = None):
        super().__init__(timeout, max_retries, client)
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.temperature, self.max_output_tokens = temperature, max_output_tokens

    def _once(self, system: str, user: str) -> str:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_output_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        resp = self.client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code != 200:
            raise _map_status(resp.status_code)
        try:
            text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, ValueError, TypeError) as e:
            raise LLMBadResponse("Format respons LLM tidak sesuai.") from e
        if not text:
            raise LLMBadResponse("Jawaban LLM kosong.")
        return text


class MockLLM:
    """LLM tiruan untuk demo dan pengujian TANPA jaringan.
    mode: 'answer' (menjawab dari konteks), 'permissive' (selalu menjawab, tidak pernah menolak: skenario terburuk untuk menguji
    lapisan pengaman lain), 'refuse' ([[DI_LUAR_KONTEKS]]), 'unknown' ([[TIDAK_TAHU]]), 'timeout', 'quota', 'unavailable', 'empty'."""
    name = "mock"

    def __init__(self, mode: str = "answer", model: str = "mock-llm"):
        self.mode, self.model = mode, model
        self.calls: List[tuple] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        m = self.mode
        if m == "timeout":
            raise LLMTimeout("simulasi timeout")
        if m == "quota":
            raise LLMQuotaExceeded("simulasi kuota habis")
        if m == "unavailable":
            raise LLMUnavailable("simulasi layanan down")
        if m == "empty":
            raise LLMBadResponse("simulasi jawaban kosong")
        if m == "refuse":
            return "[[DI_LUAR_KONTEKS]]"
        if m == "unknown":
            return "[[TIDAK_TAHU]]"
        # 'answer' dan 'permissive': kutip baris konteks pertama
        ctx = ""
        for line in user.splitlines():
            if line.startswith("[1]"):
                ctx = line[3:].strip()
                break
        return f"Halo Kak! {ctx}" if ctx else "Halo Kak! Ada yang bisa dibantu?"


def build_llm(s: Settings, gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"):
    """Kembalikan klien LLM sesuai konfigurasi, atau None bila tidak dikonfigurasi."""
    p = s.llm_provider
    if p == "gemini":
        try:
            if s.llm_api_style == "generate_content":
                return GeminiGenerateContentClient(s.gemini_api_key, s.llm_model, s.llm_timeout_s, s.llm_max_retries, s.llm_temperature,
                                                   s.llm_max_output_tokens, base_url=gemini_base_url)
            return GeminiInteractionsClient(s.gemini_api_key, s.llm_model, s.llm_timeout_s, s.llm_max_retries, s.llm_max_output_tokens,
                                            s.llm_thinking_level, base_url=gemini_base_url)
        except LLMNotConfigured:
            log.warning("LLM_PROVIDER=gemini tetapi GEMINI_API_KEY kosong: LLM nonaktif, layanan memakai fallback admin.")
            return None
    if p == "openai_compat":
        return OpenAICompatClient(s.openai_base_url, s.llm_model, s.openai_api_key, s.llm_timeout_s, s.llm_max_retries, s.llm_temperature, s.llm_max_output_tokens)
    if p == "mock":
        return MockLLM("answer")
    return None
