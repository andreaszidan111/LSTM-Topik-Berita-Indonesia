"""Text preprocessing module matching the training notebook implementation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

NEGATION_WORDS: frozenset[str] = frozenset({"tidak", "bukan", "belum", "jangan", "tanpa"})

DEFAULT_NORMALIZATION_DICT: Dict[str, str] = {
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "krn": "karena",
    "karna": "karena",
    "tdk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "dlm": "dalam",
    "sdh": "sudah",
    "blm": "belum",
}


class PreprocessingValidationError(ValueError):
    """Base validation error raised when input text cannot be processed."""


class EmptyInputError(PreprocessingValidationError):
    """Raised when the user submits an empty or whitespace-only string."""


class SymbolOnlyInputError(PreprocessingValidationError):
    """Raised when cleaning leaves no alphanumeric characters."""


class EmptyAfterPreprocessingError(PreprocessingValidationError):
    """Raised when stopword removal and stemming yield an empty string."""


@dataclass(frozen=True)
class PreprocessingResult:
    """Intermediate and final outputs from the text preprocessing pipeline."""

    raw_text: str
    cleaned_before_tokens: str
    tokens_after_normalization: List[str]
    tokens_after_stopword_removal: List[str]
    clean_text: str


def build_stemmer():
    """Create a Sastrawi Indonesian stemmer instance with O(1) dictionary lookup."""
    stemmer = StemmerFactory().create_stemmer()
    if hasattr(stemmer, "delegatedStemmer") and hasattr(stemmer.delegatedStemmer, "dictionary"):
        stemmer.delegatedStemmer.dictionary.words = set(stemmer.delegatedStemmer.dictionary.words)
    return stemmer


def get_default_stop_words() -> Set[str]:
    """Return Sastrawi stopwords while preserving Indonesian negation words."""
    stop_words = set(StopWordRemoverFactory().get_stop_words())
    stop_words.difference_update(NEGATION_WORDS)
    return stop_words


def prepare_stop_words(stop_words: Optional[Iterable[str]] = None) -> Set[str]:
    """Normalize a stopword collection and guarantee negation words are kept."""
    if stop_words is None:
        return get_default_stop_words()
    result = set(stop_words)
    result.difference_update(NEGATION_WORDS)
    return result


def clean_raw_text(text: object) -> str:
    """Run case folding and regex cleaning identically to the training notebook."""
    if text is None:
        return ""
    text_str = str(text)
    if text_str.lower() == "nan" and not isinstance(text, str):
        return ""

    # 1. Case folding
    folded = text_str.casefold()

    # 2. Text cleaning
    folded = re.sub(r"<[^>]+>", " ", folded)  # tag HTML
    folded = re.sub(r"https?://\S+|www\.\S+", " ", folded)  # URL
    folded = re.sub(r"\b[\w.%-]+@[\w.-]+\.[a-zA-Z]{2,}\b", " ", folded)  # email
    folded = re.sub(r"[\r\n\t]+", " ", folded)
    # Pertahankan huruf, angka, dan spasi; karakter lain menjadi spasi.
    folded = re.sub(r"[^a-z0-9\s]", " ", folded)
    folded = re.sub(r"\s+", " ", folded).strip()
    return folded


def analyze_preprocessing(
    text: object,
    normalization_dict: Optional[Dict[str, str]] = None,
    stop_words: Optional[Iterable[str]] = None,
    stemmer=None,
) -> PreprocessingResult:
    """Validate and preprocess text while returning intermediate pipeline details."""
    if text is None or not str(text).strip():
        raise EmptyInputError(
            "Teks berita masih kosong. Silakan masukkan teks berita berbahasa Indonesia terlebih dahulu."
        )

    raw_text = str(text)
    cleaned_before_tokens = clean_raw_text(raw_text)
    if not cleaned_before_tokens:
        raise SymbolOnlyInputError(
            "Teks berita hanya berisi simbol, tanda baca, tag HTML, URL, email, atau karakter yang tidak dapat diproses."
        )

    norm_map = DEFAULT_NORMALIZATION_DICT if normalization_dict is None else normalization_dict
    active_stop_words = prepare_stop_words(stop_words)
    active_stemmer = build_stemmer() if stemmer is None else stemmer

    # 3. Normalisasi & 4. Tokenisasi berbasis spasi
    tokens = cleaned_before_tokens.split()
    tokens_norm = [norm_map.get(token, token) for token in tokens]

    # 5. Stopword removal
    tokens_filtered = [token for token in tokens_norm if token not in active_stop_words]
    if not tokens_filtered:
        raise EmptyAfterPreprocessingError(
            "Teks menjadi kosong setelah proses preprocessing (semua kata termasuk stopword). "
            "Masukkan teks berita yang lebih lengkap."
        )

    # 6. Stemming
    text_stemmed = active_stemmer.stem(" ".join(tokens_filtered))
    text_stemmed = re.sub(r"\s+", " ", text_stemmed).strip()
    if not text_stemmed:
        raise EmptyAfterPreprocessingError(
            "Teks menjadi kosong setelah proses stemming. Masukkan teks berita yang lebih lengkap."
        )

    return PreprocessingResult(
        raw_text=raw_text,
        cleaned_before_tokens=cleaned_before_tokens,
        tokens_after_normalization=tokens_norm,
        tokens_after_stopword_removal=tokens_filtered,
        clean_text=text_stemmed,
    )


def preprocess_text(
    text: object,
    normalization_dict: Optional[Dict[str, str]] = None,
    stop_words: Optional[Iterable[str]] = None,
    stemmer=None,
) -> str:
    """Notebook-compatible preprocessing function returning empty string on empty input."""
    if text is None:
        return ""
    if isinstance(text, float):
        import math

        if math.isnan(text):
            return ""

    cleaned = clean_raw_text(text)
    if not cleaned:
        return ""

    norm_map = DEFAULT_NORMALIZATION_DICT if normalization_dict is None else normalization_dict
    active_stop_words = prepare_stop_words(stop_words)
    active_stemmer = build_stemmer() if stemmer is None else stemmer

    tokens = cleaned.split()
    tokens = [norm_map.get(token, token) for token in tokens]
    tokens = [token for token in tokens if token not in active_stop_words]

    text_stemmed = active_stemmer.stem(" ".join(tokens))
    text_stemmed = re.sub(r"\s+", " ", text_stemmed).strip()
    return text_stemmed
