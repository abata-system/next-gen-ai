import re
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

PREPROCESSING_VERSION = "2.0"

_stemmer = StemmerFactory().create_stemmer()

# Kata kunci domain yang dipertahankan apa adanya (tidak di-stem).
PROTECTED_WORDS = frozenset({
    "pesanan", "memesan", "memesankan", "dipesan", "pemesanan", "pemesan",
})

# Kamus normalisasi informal -> baku. Nilai "" berarti kata dibuang.
# Disusun manual dari kosakata chat Indonesia yang umum; bukan hasil belajar dari data uji.
SLANG_MAP = {
    # kata tanya
    "gimana": "bagaimana", "gmn": "bagaimana", "gmna": "bagaimana", "bgmn": "bagaimana",
    "brp": "berapa", "brapa": "berapa", "berapaan": "berapa", "brpa": "berapa",
    "knp": "kenapa", "kenapa": "mengapa",
    # negasi dan status
    "nggak": "tidak", "nggk": "tidak", "ngga": "tidak", "gak": "tidak", "ga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak",
    "udah": "sudah", "udh": "sudah", "sdh": "sudah", "dah": "sudah",
    "blm": "belum", "belom": "belum",
    # singkatan umum
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "krn": "karena", "karna": "karena",
    "bs": "bisa", "bsa": "bisa", "jd": "jadi", "sm": "sama", "hrg": "harga",
    "doang": "saja", "aja": "saja", "aj": "saja",
    "sampe": "sampai", "nyampe": "sampai", "liat": "lihat",
    # istilah pemesanan
    "pesen": "pesan", "mesen": "memesan", "pesenan": "pesanan", "orderan": "pesanan",
    "order": "pesan", "ngorder": "memesan", "tartar": "tar tar",
    # kata pengisi percakapan (dibuang)
    "sih": "", "dong": "", "deh": "", "nih": "", "ya": "", "yah": "", "yaa": "", "lah": "",
    "kak": "", "kakak": "", "kk": "", "min": "", "plis": "", "pls": "",
}


@lru_cache(maxsize=None)
def _stem_word(word: str) -> str:
    return _stemmer.stem(word)


def clean_text(text: str) -> str:
    """Huruf kecil, buang angka/tanda baca/simbol, rapikan spasi."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_tokens(text: str) -> list:
    """clean_text + normalisasi informal (tanpa stemming)."""
    out = []
    for tok in clean_text(text).split():
        rep = SLANG_MAP.get(tok, tok)
        out.extend(rep.split())
    return out


def preprocess_text(text: str) -> str:
    """Pipeline model (v2.0): bersihkan, normalisasi informal, stem kecuali kata kunci domain."""
    return " ".join(t if t in PROTECTED_WORDS else _stem_word(t) for t in normalize_tokens(text))


def preprocess_text_v1(text: str) -> str:
    """Pipeline versi 1.0 (hanya untuk perbandingan/ablasi): bersihkan + stem semua kata."""
    return " ".join(_stem_word(t) for t in clean_text(text).split())


def preprocess_text_nostem(text: str) -> str:
    """Bersihkan + normalisasi informal, tanpa stemming (hanya untuk ablasi)."""
    return " ".join(normalize_tokens(text))
