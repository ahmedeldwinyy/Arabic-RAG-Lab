"""Generate the two sample PDFs in data/pdf_samples/ from corpus documents.

They are drawn with logical-order Arabic text (no shaping), which keeps the
extracted text clean and makes the PDF path deterministic to test. Real PDFs
from Word/Acrobat store shaped glyphs in visual order; see docs/pdf_notes.md.

Run:  python scripts/make_pdf_samples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
FONT = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
SOURCES = {
    "ضمان-الجودة": "quality-assurance-sample.pdf",
    "كايزن": "kaizen-sample.pdf",
}


def wrap(text: str, width: int = 78) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def main() -> int:
    if not Path(FONT).exists():
        print(f"font not found: {FONT}", file=sys.stderr)
        return 1
    pdfmetrics.registerFont(TTFont("NaskhArabic", FONT))
    out_dir = ROOT / "data" / "pdf_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    for doc_stem, pdf_name in SOURCES.items():
        source = ROOT / "data" / "corpus" / f"{doc_stem}.txt"
        if not source.exists():
            print(f"skip {doc_stem}: not in corpus")
            continue
        paragraphs = [p.strip() for p in source.read_text(encoding="utf-8").split("\n") if p.strip()]
        canvas_obj = canvas.Canvas(str(out_dir / pdf_name), pagesize=A4)
        canvas_obj.setFont("NaskhArabic", 11)
        y = 800
        for paragraph in paragraphs[:12]:
            for line in wrap(paragraph):
                if y < 70:
                    canvas_obj.showPage()
                    canvas_obj.setFont("NaskhArabic", 11)
                    y = 800
                canvas_obj.drawString(50, y, line)
                y -= 17
            y -= 8
        canvas_obj.save()
        print(f"wrote {out_dir / pdf_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
