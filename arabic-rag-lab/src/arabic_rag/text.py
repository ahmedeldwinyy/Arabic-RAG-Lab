"""Arabic text handling: normalization, tokenization, sentence splitting.

The point of this module is that Arabic retrieval breaks in ways English does
not: the same word is written with or without diacritics, with alef/hamza
variants (أ إ آ ا), with ta-marbuta or ha (ة ه), with tatweel padding, with
Arabic-Indic digits, and with clitics glued on (و، ف، ب، ك، ل، ال). A naive
pipeline treats all of those as different strings, which is why recall suffers.
"""
from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

# --- character classes -------------------------------------------------------

TATWEEL = "\u0640"
DIACRITICS = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u08d3-\u08e1"
ZERO_WIDTH = "\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff"
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_ARABIC_INDIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

_DIACRITICS_RE = re.compile(f"[{DIACRITICS}]")
_ZERO_WIDTH_RE = re.compile(f"[{ZERO_WIDTH}]")
_TATWEEL_RE = re.compile(TATWEEL)
_WS_RE = re.compile(r"\s+")

_LETTER_MAP = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
}
_DIGIT_MAP = {**{d: str(i) for i, d in enumerate(ARABIC_INDIC_DIGITS)},
              **{d: str(i) for i, d in enumerate(EXTENDED_ARABIC_INDIC_DIGITS)}}

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Prefixes that are clitics in Arabic rather than part of the stem.
_CONJUNCTIONS = ("و", "ف")
_PREPOSITIONS = ("ب", "ك", "ل")
_DEFINITE_ARTICLE = "ال"

LEVELS = ("none", "light", "full")


def _map_chars(text: str, mapping: dict) -> str:
    return text.translate(str.maketrans(mapping))


def normalize(text: str, level: str = "full") -> str:
    """Return a normalized single-line view of ``text`` used for matching.

    level="none"   only collapse whitespace (the naive baseline)
    level="light"  + NFKC (repairs shaped PDF glyphs) and zero-width removal
    level="full"   + diacritics/tatweel removal, letter and digit unification,
                     punctuation removal
    """
    if level not in LEVELS:
        raise ValueError(f"unknown normalization level: {level!r}")
    if level == "none":
        return _WS_RE.sub(" ", text).strip()
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    if level == "light":
        return _WS_RE.sub(" ", text).strip()
    text = _DIACRITICS_RE.sub("", text)
    text = _TATWEEL_RE.sub("", text)
    text = _map_chars(text, _LETTER_MAP)
    text = _map_chars(text, _DIGIT_MAP)
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return _WS_RE.sub(" ", text).strip()


def stem_light(token: str) -> str:
    """Strip common Arabic clitics. Not a morphological analyzer.

    Handles the conjunction و/ف, the prepositions ب/ك/ل and the definite
    article ال. It deliberately does not touch suffixes: stripping them without
    a lexicon hurts more than it helps on this corpus.
    """
    for prefix in _CONJUNCTIONS:
        if token.startswith(prefix) and len(token) > len(prefix) + 3:
            token = token[len(prefix):]
            break
    for prefix in _PREPOSITIONS:
        if token.startswith(prefix) and len(token) > len(prefix) + 3:
            token = token[len(prefix):]
            break
    if token.startswith(_DEFINITE_ARTICLE) and len(token) > 4:
        token = token[len(_DEFINITE_ARTICLE):]
    return token


def tokenize(text: str, level: str = "full", stem: bool = False) -> List[str]:
    """Normalize then split into word tokens."""
    normalized = normalize(text, level)
    tokens = [t for t in _WORD_RE.findall(normalized) if t]
    if stem:
        tokens = [stem_light(t) for t in tokens]
    return tokens


def char_ngrams(text: str, n: int = 3) -> List[str]:
    """Character n-grams over a normalized string, spaces collapsed to '_'."""
    compact = normalize(text, "full").replace(" ", "_")
    if len(compact) < n:
        return [compact] if compact else []
    return [compact[i:i + n] for i in range(len(compact) - n + 1)]


# --- sentence splitting ------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?؟\u06d4]+[\s\"'»)]*")


def split_sentences(text: str) -> List[Tuple[int, int]]:
    """Split ``text`` into sentence spans (start, end), preserving offsets.

    Newlines are hard boundaries; a period between two digits is not a
    boundary (so "1.5" and "2024.12" survive).
    """
    spans: List[Tuple[int, int]] = []
    block_start = 0
    for line in text.splitlines(keepends=True):
        line_end = block_start + len(line)
        seg_start = block_start
        for match in _SENTENCE_END.finditer(text, block_start, line_end):
            if match.group().startswith("."):
                before = text[match.start() - 1] if match.start() > block_start else ""
                after = text[match.end()] if match.end() < len(text) else ""
                if before.isdigit() and after.isdigit():
                    continue
            seg_end = match.end()
            if text[seg_start:seg_end].strip():
                spans.append((seg_start, seg_end))
            seg_start = seg_end
        if text[seg_start:line_end].strip():
            spans.append((seg_start, line_end))
        block_start = line_end
    return spans


def sentences(text: str) -> List[str]:
    return [text[s:e].strip() for s, e in split_sentences(text) if text[s:e].strip()]


def is_heading(line: str) -> bool:
    """A short line with no sentence punctuation is treated as a heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return False
    return not re.search(r"[.!?؟\u06d4]", stripped)


def snippet(text: str, limit: int = 160) -> str:
    flat = _WS_RE.sub(" ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"
