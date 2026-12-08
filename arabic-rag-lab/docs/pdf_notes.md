# Arabic text in PDFs: what actually happens

The brief asked for PDF ingestion. The loader is there (`loaders.read_pdf` plus
`loaders.repair_arabic_pdf_text`), and it works, but the quality of Arabic text
coming out of a PDF depends almost entirely on who produced the PDF. This note
records what I measured rather than what I hoped.

## What the extractor gets

Two PDFs were generated from the same source document, `data/corpus/ضمان-الجودة.txt`,
with two different tools:

| producer | raw extraction | after `repair_arabic_pdf_text` |
|---|---|---|
| ReportLab, shaped text (arabic-reshaper + python-bidi) | 1.0% token overlap with the source | 17.5% |
| Headless Chrome printing RTL HTML | 0.5% | 22.5% |
| ReportLab, logical-order text (samples in `data/pdf_samples/`) | 1.0% | 40.2% |

"Token overlap" is the share of the source document's distinct normalized tokens
that appear anywhere in the extracted text. 100% means a perfect extraction.

Every one of these PDFs came back from the extractor in *visual* order: the
words are in reverse sequence, and depending on the producer the letters are
mirrored as well. `repair_arabic_pdf_text` detects both cases and puts the line
back together:

- a line whose words end in `لا` (the definite article `ال` reversed) is mirrored,
  so the whole line is reversed character by character;
- a line that starts with sentence-final punctuation or ends with an opening
  bracket was laid out visually, so the word sequence is reversed;
- anything else is left untouched.

That recovers a usable fraction of the text but not enough to build an
evaluation on. The evaluation corpus is therefore plain text, and the PDF path is
covered by `tests/test_loaders.py` (loads a real PDF, asserts Arabic text comes
back) rather than by retrieval numbers.

## What a production system should do instead

- Use a layout-aware extractor that keeps reading order, for example a PDF
  library with a proper bidi-aware text layer, or an OCR pipeline (Tesseract with
  Arabic, or a cloud document AI) when the text layer is missing or broken.
- Keep the page and bounding box for every chunk so citations point at a page,
  not just a document.
- Verify extraction quality on ingest: compare the extracted token histogram
  with the document's language model, and flag documents that look mirrored
  instead of indexing garbage.

The repair heuristic stays in the repository because it costs nothing and it
turns unusable text into text that at least retrieves, but the honest summary is:
**Arabic PDF ingestion is the weakest part of this project, and the numbers above
say by how much.**
