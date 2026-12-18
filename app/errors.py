"""Format error seragam: {"error": {"code", "message", "details"}, "request_id"}."""
from typing import Any, Optional


class ServiceError(Exception):
    """Error yang dikembalikan ke pemanggil dengan kode HTTP dan kode error yang jelas."""

    def __init__(self, status_code: int, code: str, message: str, details: Optional[Any] = None, headers: Optional[dict] = None):
        super().__init__(message)
        self.status_code, self.code, self.message, self.details, self.headers = status_code, code, message, details, headers or {}


class InvalidInput(ServiceError):
    def __init__(self, message: str, details: Optional[Any] = None):
        super().__init__(422, "INVALID_INPUT", message, details)


class Unauthorized(ServiceError):
    def __init__(self):
        super().__init__(401, "UNAUTHORIZED", "API key tidak valid atau tidak dikirim (header X-API-Key).")


class RateLimited(ServiceError):
    def __init__(self, retry_after: int):
        super().__init__(429, "RATE_LIMITED", f"Terlalu banyak permintaan. Coba lagi dalam {retry_after} detik.",
                         headers={"Retry-After": str(retry_after)})


class ModelNotReady(ServiceError):
    def __init__(self, message: str = "Model klasifikasi belum siap."):
        super().__init__(503, "MODEL_NOT_READY", message)


def error_payload(code: str, message: str, request_id: str, details: Optional[Any] = None) -> dict:
    body = {"code": code, "message": message}
    if details is not None:
        body["details"] = details
    return {"error": body, "request_id": request_id}
