"""Document loading: plain text and PDF, with Arabic PDF text repair."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from .text import normalize

_PRESENTATION_RANGES = ((0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    path: str
    text: str
    meta: Dict[str, object] = field(default_factory=dict)


def _is_presentation_char(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _PRESENTATION_RANGES)


_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_LATIN_OR_DIGIT_RUN = re.compile(r"[A-Za-z0-9]+")


def _reverse_latin_runs(token: str) -> str:
    """Latin letters and digits are stored left-to-right, so a mirrored line
    leaves them backwards; put them back."""
    return _LATIN_OR_DIGIT_RUN.sub(lambda m: m.group(0)[::-1], token)


def _orientation(line: str) -> str:
    """Classify a line as "mirrored", "reversed_words" or "logical".

    Two signals are used, both cheap and dictionary-free:

    * mirrored letters - Arabic writes the definite article "ال" at the start of
      many words, so a line whose words *end* in "لا" has been reversed
      character by character.
    * a line that starts with sentence-final punctuation (".", ":", ")") or ends
      with an opening bracket was laid out in visual order, so its words are in
      reverse sequence even though the letters are fine.

    Anything else is left alone. This is a heuristic: detection of the second
    case is what makes it imperfect, which is why docs/pdf_notes.md reports the
    measured recovery rate instead of claiming it always works.
    """
    tokens = [t for t in line.split() if _ARABIC_RE.search(t)]
    if not tokens:
        return "logical"
    starts_al = sum(1 for t in tokens if t.startswith("ال"))
    ends_la = sum(1 for t in tokens if t.endswith("لا"))
    if ends_la > starts_al:
        return "mirrored"
    if line[0] in ".,:;؟!،)]" or line[-1] in "([":
        return "reversed_words"
    return "logical"


def _unmirror(line: str) -> str:
    """Undo a visual-order line: reverse the word sequence, un-reverse Latin runs."""
    words = [_reverse_latin_runs(w) for w in line.split()]
    return " ".join(reversed(words))


def repair_arabic_pdf_text(text: str) -> str:
    """Best-effort repair of Arabic text extracted from a PDF.

    PDF producers store Arabic as shaped glyphs laid out in visual order, and
    extractors hand that back mirrored and/or with the words in reverse
    sequence. The repair normalizes the glyphs with NFKC and then puts the line
    back into logical order using the orientation test above. Lines that are
    already logical are left alone. This is a heuristic, not a substitute for a
    layout-aware extractor - see docs/pdf_notes.md for the measured numbers.
    """
    fixed_lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            fixed_lines.append("")
            continue
        repaired = unicodedata.normalize("NFKC", stripped)
        orientation = _orientation(repaired)
        if orientation == "mirrored":
            repaired = repaired[::-1]
        elif orientation == "reversed_words":
            repaired = _unmirror(repaired)
        fixed_lines.append(repaired)
    return "\n".join(fixed_lines)


def read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # imported lazily so the package imports without it

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - a broken page must not kill the corpus
            pages.append("")
    return repair_arabic_pdf_text("\n".join(pages))


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1256"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _title_from_text(path: Path, text: str) -> str:
    first = text.strip().splitlines()[0] if text.strip() else path.stem
    return first.strip() if len(first.strip()) <= 80 else path.stem


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
    elif suffix in (".txt", ".md"):
        text = read_text(path)
    else:
        raise ValueError(f"unsupported file type: {path.name}")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return Document(
        doc_id=path.stem,
        title=_title_from_text(path, text),
        path=str(path),
        text=text,
        meta={"suffix": suffix, "chars": len(text)},
    )


def load_corpus(corpus_dir: str | Path) -> List[Document]:
    """Load every .txt/.md/.pdf in ``corpus_dir``, sorted by file name."""
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")
    paths = sorted(p for p in root.iterdir()
                   if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf")
                   and not p.name.startswith("."))
    docs = [load_document(p) for p in paths]
    empty = [d.doc_id for d in docs if len(normalize(d.text)) < 50]
    if empty:
        raise ValueError(f"documents with no usable text after normalization: {empty}")
    return docs
