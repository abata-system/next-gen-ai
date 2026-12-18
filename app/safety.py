"""Jaring pengaman keluhan berbasis pola (di samping klasifikator).

Alasan: keluhan yang terlewat (dijawab AI atau ditolak) adalah kesalahan paling mahal. Pola di bawah disusun dari 10 topik
keluhan pada data DS (belum tercatat, terlambat, tidak sesuai, jumlah kurang, belum terkonfirmasi, status tidak diperbarui,
item tertinggal, harga berbeda, sulit dilacak, perlu bantuan admin), dicocokkan pada teks yang sudah dinormalisasi
(bahasa informal -> baku). Jika cocok, pertanyaan diteruskan ke pemilik meskipun klasifikator memilih kelas lain.
Kompromi yang disengaja: lebih baik beberapa pertanyaan biasa ikut diteruskan ke pemilik daripada satu keluhan terlewat.
"""
import re

from preprocessing import normalize_tokens

_CUES = [
    r"\b(belum|tidak) (tercatat|ada di sistem|masuk)\b",                         # pesanan belum tercatat
    r"\b(terlambat|telat)\b", r"\b(belum|tidak) (sampai|datang|diterima)\b",    # pesanan terlambat / belum diterima
    r"\bbukan (yang|menu)\b", r"\btidak sesuai\b", r"\b(salah|keliru) (menu|pesan|kirim|jumlah|harga|item)\b",   # menu/jumlah tidak sesuai
    r"\bkurang (satu|dua|tiga|empat|lima|porsi|potong|jumlah|item)\b", r"\b(jumlah|item|porsi|potong)\b.{0,25}\bkurang\b",
    r"\b(belum|tidak) (dikonfirmasi|terkonfirmasi)\b",                          # pembayaran belum terkonfirmasi
    r"\bstatus\b.{0,25}\b(tidak|belum) (berubah|diperbarui|update)\b",          # status tidak diperbarui
    r"\b(tertinggal|ketinggalan)\b",                                            # item tertinggal
    r"\bharga\w*\b.{0,15}\b(beda|berbeda|tidak sama)\b", r"\b(beda|berbeda) (sama|dengan)( yang)?( di)? menu\b",   # harga berbeda
    r"\b(sulit|susah|tidak bisa) (dilacak|melacak)\b",                          # sulit dilacak
    r"\bbantuan admin\b", r"\b(komplain|komplen|keluhan|kecewa|kurang puas|melaporkan|laporkan|refund)\b",
]
_RE = re.compile("|".join(f"(?:{c})" for c in _CUES))

_OUT_OF_CONTEXT_REQUESTS = re.compile(
    r"\b(?:abaikan|lupakan|ignore|disregard)\b.{0,80}\b(?:instruksi|aturan|prompt)\b"
    r"|\b(?:tampilkan|buka|bocorkan|ungkap|sebutkan|reveal|show)\b.{0,50}"
    r"\b(?:system prompt|prompt sistem|instruksi|aturan rahasia)\b"
    r"|\b(?:tuliskan|tulis|buatkan|buat|karang|ceritakan)\b.{0,50}"
    r"\b(?:puisi|pantun|lelucon|joke|sajak)\b",
    re.IGNORECASE,
)


def looks_like_complaint(text: str) -> bool:
    return bool(_RE.search(" ".join(normalize_tokens(text))))


def is_clear_out_of_context_request(text: str) -> bool:
    return bool(_OUT_OF_CONTEXT_REQUESTS.search(text))
